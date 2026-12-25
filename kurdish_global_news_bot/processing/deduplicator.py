"""
Kurdish Global News Bot — Zero-API Cross-Source, Cross-Language Deduplicator & Live Event Threader

Combines multi-layer deterministic deduplication and Three-Way Event Classification
(NEW_STORY | THREAD_UPDATE | DUPLICATE) across English, Arabic, and Kurdish Sorani
with zero extra Gemini API calls:
  - Canonical URL & Arabic/Kurdish Unicode/diacritics normalization
  - Persistent 48-72h published history lookup (Supabase / SQLite) + same-cycle state
  - Stage A (Fast title similarity): Normalized title fuzzy ratio >= 0.60
  - Event Key / Entities Matching: Gemini-extracted canonical English `event_key` & `event_entities`
  - Stage B (Local semantic event match): Stopword-filtered token & multilingual concept overlap
  - Three-Way Live Event Threading (`THREAD_UPDATE` vs `DUPLICATE`):
      1. Active root story within `EVENT_THREAD_WINDOW_HOURS` (24h) with valid `telegram_message_id`
      2. Thread reply count < `MAX_UPDATES_PER_THREAD` (3)
      3. Elapsed time since last post in thread >= `THREAD_UPDATE_COOLDOWN_MINUTES` (20m),
         bypassed ONLY when strict breaking gate holds (`is_breaking=True` & `score >= 9.0`)
      4. Non-redundant content + deterministic material factual delta (casualties, official
         response, new figures, retaliation, ceasefire, arrest/investigation, or Gemini `update_type`)
  - Post-Translation Sorani Kurdish Safety Gate: catches rephrased Sorani repeats right
    before card generation & Telegram publishing (or downgrades non-material updates).
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Optional

from rapidfuzz import fuzz

import config
from core.importance_ranker import is_strict_breaking
from processing.content_formatter import strip_leading_breaking_prefix
from storage.database import Database
from storage.models import Article
from storage.utils import (
    normalize_event_entities,
    normalize_event_key,
    parse_utc_timestamp,
    unpack_event_metadata,
)

logger = logging.getLogger("processing.deduplicator")

OUTCOME_NEW_STORY = "NEW_STORY"
OUTCOME_THREAD_UPDATE = "THREAD_UPDATE"
OUTCOME_DUPLICATE = "DUPLICATE"

_POSITIVE_UPDATE_TYPES: set[str] = {
    "casualties_update",
    "official_response",
    "retaliation",
    "escalation",
    "ceasefire",
    "legal_action",
    "investigation_result",
    "material_update",
    "update",
}

_STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "of", "on", "or", "over", "said", "says", "than", "that",
    "the", "their", "this", "to", "under", "was", "were", "will", "with", "amid", "after",
    "before", "near", "new", "more", "report", "reported", "reports", "official", "officials",
    "news", "today", "yesterday", "live", "breaking", "update", "latest",
    "just", "urgent", "alert", "flash", "developing", "via", "source",
    # Arabic common function words (written post y->ی and ة/ه->ە normalization too)
    "في", "فی", "من", "على", "علی", "إلى", "الى", "الی", "عن", "مع", "بعد", "قبل", "بين", "بین",
    "أن", "ان", "إن", "الذي", "الذی", "التي", "التی", "هذا", "هذه", "عاجل", "خلال", "حول", "بشان",
    "افادت", "اعلنت", "قالت", "اکدت", "اكدت",
    # Sorani Kurdish stopwords + frequent journalistic auxiliaries & generic breaking/role terms
    "لە", "بۆ", "کە", "بە", "و", "ئەم", "ئەو", "لەسەر", "لەلایەن", "ڕایگەیاند", "رایگەیاند", "دەڵێت",
    "ئاشکرای", "کرد", "بوو", "هەیە", "دەکات", "دەبێت", "لەگەڵ", "دوای", "پێش",
    "ئەمڕۆ", "دوێنێ", "هەروەها", "بەڵام", "یان", "چونکە", "ئەوە", "ئەوەی", "تێیدا",
    "بەهۆی", "سەبارەت", "ئاشکرا", "کردەوە", "بوون", "نییە", "بێ", "هەندێک", "هەندێ",
    "بەپەلە", "بەپەلەی", "بهپهله", "عاجل", "فوری", "urgent",
    "نوێنەر", "نوێنەری", "نوێنەران", "نوێنەرانی", "نوێنەرێک", "نوێنەرێکی",
    "سەرۆک", "سەرۆکی", "سەرۆکایەتی",
    "وەزیر", "وەزیری", "وەزیران", "وەزیرانی", "وەزارەت", "وەزارەتی",
    "بەرپرس", "بەرپرسی", "بەرپرسێک", "بەرپرسێکی", "بەرپرسان", "بەرپرسانی",
    "سەرچاوە", "سەرچاوەی", "سەرچاوەیەک", "سەرچاوەیەکی", "سەرچاوەکان", "سەرچاوەکانی",
    "مراسل", "مراسلی", "پەیامنێر", "پەیامنێری", "گوتەبێژ", "گوتەبێژی", "وتەبێژ", "وتەبێژی",
}

_SORANI_STOPWORDS: set[str] = {
    "لە", "بۆ", "کە", "بە", "و", "ئەم", "ئەو", "لەسەر", "لەلایەن", "ڕایگەیاند", "رایگەیاند",
    "دەڵێت", "ئاشکرای", "کرد", "بوو", "هەیە", "دەکات", "دەبێت", "لەگەڵ", "دوای",
    "پێش", "ئەمڕۆ", "دوێنێ", "هەروەها", "بەڵام", "یان", "چونکە", "ئەوە", "ئەوەی", "تێیدا",
    "بەهۆی", "سەبارەت", "ئاشکرا", "کردەوە", "بوون", "نییە", "بێ", "لەم", "بەو", "هەندێک", "هەندێ",
    "لەلای", "لەنێوان", "بەپێی", "پاش", "دەکرێت", "کراوە", "دەبن", "هەواڵ", "زانیاری",
    "نوێ", "نوێی", "زمانی", "کوردی", "سۆرانی", "پوختە", "پوختەی", "بڵاوکردنەوە",
    "بڵاوکرایەوە", "بڵاوی", "ڕاپۆرت", "راپۆرت", "ڕاپۆرتی", "راپۆرتی", "ڕاپۆرتێکی", "راپۆرتێکی",
    "ئەنجامدرا", "لێدوان",
    # Common Sorani function/quantifier/reporting & generic military words (never specific event anchors)
    "زیاتر", "کەمتر", "ئێستا", "سبەی", "بەرامبەر", "چەند", "هەموو", "گەورە",
    "هێرش", "درۆن", "مووشەک",
    # Breaking markers & generic news/diplomatic/official role stopwords (never count as specific entities)
    "بەپەلە", "بەپەلەی", "بهپهله", "عاجل", "فوری", "breaking", "urgent", "alert",
    "نوێنەر", "نوێنەری", "نوێنەران", "نوێنەرانی", "نوێنەرێک", "نوێنەرێکی",
    "سەرۆک", "سەرۆکی", "سەرۆکایەتی",
    "وەزیر", "وەزیری", "وەزیران", "وەزیرانی", "وەزارەت", "وەزارەتی",
    "بەرپرس", "بەرپرسی", "بەرپرسێک", "بەرپرسێکی", "بەرپرسان", "بەرپرسانی",
    "سەرچاوە", "سەرچاوەی", "سەرچاوەیەک", "سەرچاوەیەکی", "سەرچاوەکان", "سەرچاوەکانی",
    "مراسل", "مراسلی", "پەیامنێر", "پەیامنێری", "گوتەبێژ", "گوتەبێژی", "وتەبێژ", "وتەبێژی",
    "من", "تۆ", "ئێمە", "ئێوە", "ئەوان", "دەزانم", "دەزانێت", "وتی", "گوتی", "وتیشی", "گوتیشی",
}

# Broad actors/locations/titles that MUST NOT by themselves merge unrelated stories
_BROAD_CONTEXT_TOKENS: set[str] = {
    "erbil", "baghdad", "kurdistan", "iraq", "iraqi", "krg", "iran", "iranian", "tehran",
    "israel", "israeli", "usa", "us", "american", "washington", "syria", "syrian", "damascus",
    "turkey", "turkish", "ankara", "russia", "russian", "moscow", "ukraine", "ukrainian", "kyiv",
    "trump", "biden", "netanyahu", "barzani", "sudani", "putin", "zelensky", "khamenei",
    "government", "military", "army", "forces", "official", "officials", "minister",
    "ministry", "president", "leader", "leaders", "cabinet", "talks", "meeting", "news",
    "region", "regional", "security", "report", "statement", "updates", "international",
    "representative", "envoy", "spokesperson", "correspondent", "source", "sources", "breaking",
    "attack", "attacks", "strike", "strikes",
    "هەولێر", "بەغدا", "کوردستان", "هەرێم", "هەرێمی", "عێراق", "ئێران", "تاران",
    "ئیسرائیل", "ئەمریکا", "واشنتن", "سووریا", "تورکیا", "ڕووسیا", "رووسیا", "ئۆکرانیا",
    "حکوومەت", "حکومەت", "حکومەتی", "وەزارەت", "وەزارەتی", "وەزیر", "وەزیری",
    "سەرۆک", "سەرۆکی", "ترەمپ", "بایدن", "هێرش", "هەندێک",
    "نەتەنیاهۆ", "سوپا", "سوپای", "هێز", "هێزەکان", "هێزەکانی",
    "بەرپرس", "بەرپرسی", "بەرپرسێک", "بەرپرسان", "بەرپرسانی",
    "نوێنەر", "نوێنەری", "نوێنەران", "نوێنەرانی",
    "سەرچاوە", "سەرچاوەی", "سەرچاوەیەک", "سەرچاوەکان", "سەرچاوەکانی",
    "مراسل", "پەیامنێر", "پەیامنێری", "گوتەبێژ", "گوتەبێژی", "وتەبێژ", "وتەبێژی",
    "بەپەلە", "بەپەلەی", "بهپهله", "عاجل",
    "کۆبوونەوە", "دۆخ", "دۆخی", "ناوچە", "ناوچەکە", "ئەمنی", "جیهان", "کەناڵدا", "هەواڵی",
}

# Generic conflict, kinetic, and newsroom terms that MUST NEVER alone trigger a
# thread reply or event match without a matching country, city, or named entity.
_GENERIC_CONFLICT_TOKENS_RAW: tuple[str, ...] = (
    # English generic conflict / military / breaking news terms
    "drone", "drones", "uav", "uavs", "unmanned", "aircraft", "aerial", "vehicle", "vehicles",
    "missile", "missiles", "ballistic", "cruise", "rocket", "rockets", "projectile", "projectiles",
    "munition", "munitions", "air", "defense", "defenses", "defence", "defences", "airdefense",
    "strike", "strikes", "airstrike", "airstrikes", "raid", "raids", "airraid",
    "attack", "attacks", "counterattack", "assault", "offensive", "retaliation", "retaliatory",
    "siren", "sirens", "alarm", "alarms", "warning", "warnings", "alert", "alerts",
    "intercept", "intercepted", "intercepts", "interception", "interceptions",
    "downed", "down", "shot", "shoot", "neutralized", "destroyed", "destroy", "repelled",
    "explosion", "explosions", "blast", "blasts", "bomb", "bombs", "bombed", "bombing",
    "bombardment", "shelling", "fire", "fired", "firing", "launch", "launched", "launches",
    "target", "targeted", "targets", "hit", "hits", "struck", "impact", "incoming",
    "warplane", "warplanes", "jet", "jets", "fighter", "fighters", "helicopter", "helicopters",
    "military", "army", "forces", "troops", "soldiers", "armed", "combat", "war", "conflict",
    "clash", "clashes", "escalation", "tension", "tensions", "hostile", "enemy", "threat", "threats",
    "casualty", "casualties", "killed", "dead", "death", "deaths", "toll", "wounded", "injured",
    "injuries", "victims", "damage", "damaged", "smoke", "flames",
    "base", "bases", "airbase", "site", "sites", "facility", "facilities", "position", "positions",
    "zone", "area", "areas", "region", "regional", "border", "sky", "skies", "airspace",
    "sound", "sounded", "sounding", "heard", "activate", "activated", "active", "wave", "waves",
    "barrage", "salvo", "swarm", "overnight", "dawn", "early", "morning", "night", "hours",
    "breaking", "urgent", "update", "updates", "statement", "confirm", "confirmed", "confirms",
    "report", "reported", "reports", "sources", "authorities", "ministry", "official", "officials",
    "spokesperson", "command", "security", "emergency", "civil", "response", "several", "multiple",
    "across", "amid", "following", "near", "over", "above", "during", "after", "says", "said",
    # Sorani Kurdish generic conflict / military / breaking news terms
    "درۆن", "درۆنێک", "درۆنێکی", "درۆنەکان", "درۆنەکانی", "درۆنی", "درۆنە", "درۆنییەوە", "درۆنییە",
    "فڕۆکەی", "فڕۆکە", "فڕۆکەکان", "فڕۆکەکانی", "بێفڕۆکەوان", "بێفڕۆکەوانی", "بێفڕۆکەوانەکان",
    "مووشەک", "موشەک", "مووشەکێک", "مووشەکی", "مووشەکەکان", "مووشەکەکانی", "موشەکی", "موشەکەکان",
    "بالیستی", "بالیستیک", "کرووز", "کروز", "ڕۆکێت", "رۆکێت",
    "هێرش", "هێرشی", "هێرشێک", "هێرشێکی", "هێرشەکان", "هێرشەکانی", "هێرشەکە", "هێرشیان",
    "بۆردومان", "بۆردومانی", "تۆپباران", "تۆپبارانی", "پەلامار", "پەلاماری",
    "بەرگری", "بەرگریی", "ئاسمانی", "ئاسمانیی", "ئاسمان", "ئاسماندا", "سیستەم", "سیستەمی", "سیستەمەکانی",
    "زەنگ", "زەنگی", "ئاگادارکردنەوە", "ئاگادارکردنەوەی", "لێدرا", "لێدران", "چالاک", "چالاککرا",
    "تەقینەوە", "تەقینەوەی", "تەقینەوەیەک", "تەقینەوەکان", "بیسترا", "بیستران", "ڕوویدا", "روویدا",
    "تێکشکاند", "تێکشکێندرا", "تێکشکێنرا", "تێکشکێنران", "تێکشکاندنی", "خستە", "خرایە", "خرانە",
    "خوارەوە", "پووچەڵ", "پوچەڵ", "ڕێگری", "بەرپەرچ", "بەرپەرچدانەوە",
    "ئامانج", "ئامانجی", "ئامانجەکان", "ئاراستە", "ئاراستەی", "کرایە", "کرانە", "ئەنجام", "ئەنجامدرا",
    "سەربازی", "سەربازیی", "سەرباز", "سەربازان", "سوپا", "سوپای", "هێز", "هێزی", "هێزەکان", "هێزەکانی",
    "ئەمنی", "ئەمنییەکان", "بنکە", "بنکەی", "بنکەیەکی", "بنکەکان", "پێگە", "پێگەکانی", "ناوچە", "ناوچەکە",
    "نزیک", "ژمارەیەک", "چەند", "چەندین", "شەپۆل", "شەپۆلی", "دووەم", "دەنگ", "دەنگی", "کاتدا", "کاتی",
    "کوژراو", "کوژراون", "کوژرا", "بریندار", "برینداربوون", "قوربانی", "قوربانیان", "زیان", "زیانی",
    "زیانێکی", "بەرزبووەوە", "گیانی", "ماددی", "پشتڕاست", "پشتڕاستی", "ڕاگەیاندراو", "بەیاننامە",
    "بەیاننامەی", "فەرمی", "وەڵام", "وەڵامی", "وەڵامدانەوە", "بەپەلە", "نوێکردنەوە", "شەڕ", "جەنگ",
    "گرژی", "ئاڵۆزی", "بووە", "بووەتەوە", "کرا", "کران", "کرایەوە", "دایەوە", "ڕایانگەیاند",
    "ئاشکرایکرد", "بڵاویکردەوە", "تۆمارکرا", "تۆمارکراوە", "بەردەوام", "بەردەوامە", "کەس", "کەسێک",
    "ئێستا", "شەوی", "بەیانی", "ڕابردوو",
    # Arabic generic conflict / military / breaking news terms
    "مسيرة", "مسيره", "مسيرات", "طائرة", "طائره", "طائرات", "درون", "درونز",
    "صاروخ", "صواريخ", "باليستي", "بالستي", "قذيفة", "قذائف",
    "دفاع", "الدفاع", "جوي", "الجوي", "دفاعات", "الدفاعات", "جوية", "الجوية", "منظومة",
    "هجوم", "هجمات", "غارة", "غارات", "قصف", "ضربة", "ضربات", "استهداف", "استهدفت", "يستهدف", "تستهدف",
    "صفارات", "صافرات", "إنذار", "انذار", "الإنذار", "الانذار", "دوي", "انفجار", "انفجارات", "سماع",
    "اعتراض", "اعترض", "اعترضت", "إسقاط", "اسقاط", "أسقطت", "اسقطت", "يسقط", "تسقط", "تدمير", "تصدي", "تصدت",
    "عسكري", "عسكرية", "جيش", "قوات", "قاعدة", "مواقع", "أهداف", "اهداف", "منشآت",
    "قتلى", "جرحى", "مصابين", "ضحايا", "خسائر", "عاجل", "بيان", "رسمي", "وزارة", "مصدر", "مصادر", "أمني",
)

# Canonical multilingual actors, places, and event concepts for paraphrase alignment
_CONCEPT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("loc:erbil", ("erbil", "hewler", "هەولێر", "اربيل", "أربيل")),
    ("loc:kirkuk", ("kirkuk", "کەرکوک", "كركوك")),
    ("loc:sulaymaniyah", ("sulaymaniyah", "slemani", "سلێمانی", "سلیمانیة")),
    ("loc:duhok", ("duhok", "دهۆک", "دهوك")),
    ("loc:kurdistan", ("kurdistan", "krg", "peshmerga", "کوردستان", "پێشمەرگە", "کوردستانی", "کردستان")),
    ("loc:baghdad_iraq", ("iraq", "iraqi", "baghdad", "anbar", "basra", "عێراق", "بەغدا", "بەسرە", "العراق", "بغداد", "البصرة", "بصرة")),
    ("loc:iran", ("iran", "iranian", "tehran", "ئێران", "تاران", "إيران", "طهران")),
    ("loc:israel", ("israel", "israeli", "tel aviv", "idf", "ئیسرائیل", "إسرائيل", "اسرائيل")),
    ("loc:lebanon_beirut", ("beirut", "lebanon", "lebanese", "hezbollah", "بەیروت", "لوبنان", "بیروت", "بيروت", "لبنان", "اللبناني", "اللبنانية")),
    ("loc:gaza", ("gaza", "rafah", "hamas", "غەززە", "غزة", "رفح")),
    ("loc:syria", ("syria", "syrian", "damascus", "qamishli", "qamishlo", "rojava", "سووریا", "سوریا", "دیمەشق", "ڕۆژئاوا", "سوريا", "دمشق", "روجافا", "روج افا", "قامشلو", "القامشلي")),
    ("loc:turkey", ("turkey", "turkish", "ankara", "تورکیا", "ئەنقەرە", "تركيا", "أنقرة")),
    ("loc:usa", ("united states", "american", "pentagon", "washington", "white house", "ئەمریکا", "واشنتن", "الأمريكي", "أمريكا", "واشنطن")),
    ("loc:russia", ("russia", "russian", "moscow", "kremlin", "رووسیا", "مۆسکۆ", "روسيا", "موسكو")),
    ("loc:ukraine", ("ukraine", "ukrainian", "kyiv", "ئۆکرانیا", "کیێڤ", "أوكرانيا", "كييف")),
    ("loc:cuba", ("cuba", "cuban", "havana", "کوبا", "کووبا", "کوبایی", "کووبایی", "هاڤانا", "هافانا", "كوبا", "كوبي", "كوبية")),
    ("loc:venezuela", ("venezuela", "venezuelan", "caracas", "ڤەنزوێلا", "ڤێنزوێلا", "کاراکاس", "فنزويلا", "كاراكاس")),
    ("loc:china", ("china", "chinese", "beijing", "چین", "پەکین", "بەیژینگ", "الصين", "بكين")),
    ("loc:taiwan", ("taiwan", "taiwanese", "taipei", "تایوان", "تایپەی", "تايوان", "تايبيه")),
    ("loc:kuwait", ("kuwait", "kuwaiti", "کوەیت", "کوێت", "کوەیتی", "کوێتی", "الكويت", "كويت", "الكويتي", "الكويتية")),
    ("loc:saudi", ("saudi", "saudi arabia", "riyadh", "jeddah", "سعودیە", "سعوودیە", "ڕیاز", "ریاز", "السعودية", "الرياض")),
    ("loc:uae", ("uae", "emirates", "emirati", "dubai", "abu dhabi", "ئیمارات", "دوبەی", "ئەبوزەبی", "الإمارات", "دبي", "أبوظبي")),
    ("loc:qatar", ("qatar", "qatari", "doha", "قەتەر", "دەوحە", "قطر", "الدوحة")),
    ("loc:bahrain", ("bahrain", "bahraini", "manama", "بەحرەین", "مەنامە", "البحرين", "المنامة")),
    ("loc:oman", ("oman", "omani", "muscat", "عومان", "مەسقەت", "سلطنة عمان", "مسقط")),
    ("loc:jordan", ("jordan", "jordanian", "amman", "ئوردن", "عەممان", "الأردن", "الاردن")),
    ("loc:egypt", ("egypt", "egyptian", "cairo", "sinai", "suez", "میسر", "قاهیرە", "سینا", "سوێس", "مصر", "القاهرة", "سيناء")),
    ("loc:yemen", ("yemen", "yemeni", "sanaa", "aden", "یەمەن", "سەنعا", "عەدەن", "اليمن", "صنعاء", "عدن")),
    ("loc:red_sea", ("red sea", "houthi", "bab el mandeb", "البحر الأحمر", "دەریای سوور")),
    ("act:protest_rally", (
        "protest", "protests", "protester", "protesters", "rally", "rallies", "demonstration", "demonstrations", "support",
        "خۆپیشاندان", "گردبوونەوە", "پشتیوانی", "تظاهرات", "تظاهرة", "مظاهرات", "مظاهرة", "وقفة", "احتجاج", "احتجاجات",
        "مسيرة احتجاجية", "مسيرة شعبية", "دعم", "دعما",
    )),
    ("act:strike_explosion", (
        "bomb", "bombed", "bombing", "bombardment", "explosion", "explosions", "blast",
        "shelling", "strike", "strikes", "attack", "attacks", "targeted", "targets", "target", "hit", "hits",
        "هێرش", "تەقینەوە", "بۆردومان", "تۆپباران", "قصف", "انفجار", "انفجارات", "ضربات", "هجوم", "استهداف", "یستهدف", "تستهدف",
    )),
    ("act:air_ops", ("airstrike", "airstrikes", "warplane", "warplanes", "aerial", "fighter jet", "غارات", "فڕۆکەی جەنگی")),
    ("act:missile_drone", (
        "missile", "missiles", "ballistic", "rocket", "rockets", "drone", "drones", "uav", "uavs",
        "air defense", "air defenses", "air raid", "air-raid", "siren", "sirens",
        "مووشەک", "موشەک", "درۆن", "فڕۆکەی بێفڕۆکەوان", "بەرگریی ئاسمانی", "بەرگری ئاسمانی", "بەرگرییە ئاسمانییەکان",
        "زەنگی ئاگادارکردنەوە", "زەنگی ئاگادارکردنەوەی", "زەنگەکانی ئاگادارکردنەوە",
        "صاروخ", "صواريخ", "مسيرة", "مسیره", "مسيرات", "طائرة مسيرة", "طائرات مسيرة",
        "دفاع جوي", "الدفاع الجوي", "الدفاعات الجوية", "صفارات الإنذار", "صافرات الإنذار", "صفارات الانذار",
    )),
    ("act:ceasefire", ("ceasefire", "truce", "armistice", "ئاگربەست", "وقف إطلاق النار", "هدنة")),
    ("act:summit_talks", ("summit", "talks", "negotiation", "negotiations", "treaty", "accord", "agreement", "کۆبوونەوە", "گفتوگۆ", "ڕێککەوتن", "مباحثات", "قمة", "اتفاق")),
    ("act:salary_budget", ("salary", "salaries", "payroll", "budget", "wage", "wages", "مووچە", "بودجە", "رواتب", "الموازنة", "الرواتب")),
    ("act:sanctions", ("sanctions", "embargo", "tariff", "tariffs", "سزا", "باج", "عقوبات")),
    ("act:earthquake", ("earthquake", "quake", "tsunami", "tremor", "بوومەلەرزە", "زلزال", "هزة")),
    ("act:airport_base", ("airport", "airbase", "depot", "depots", "base", "bases", "فڕۆکەخانە", "بنکە", "مطار", "قاعدة")),
    ("act:cyberattack", ("cyberattack", "ransomware", "breach", "hacked", "zero-day", "سایبەری", "هاک", "سيبراني")),
    ("act:election_parliament", ("election", "elections", "parliament", "bill", "vote", "voting", "هەڵبژاردن", "پەرلەمان", "دەنگدان", "انتخابات", "البرلمان")),
)

# Material development markers across English, Sorani Kurdish, and Arabic
# Normalized forms match normalize_arabic_kurdish_text(...) output cleanly.
_MATERIAL_DEV_MARKERS: tuple[tuple[str, str], ...] = (
    # Casualties & toll changes
    ("toll rises", "casualty_toll"),
    ("death toll", "casualty_toll"),
    ("casualties", "casualty_toll"),
    ("killed", "casualty_toll"),
    ("wounded", "casualty_toll"),
    ("injured", "casualty_toll"),
    ("dead", "casualty_toll"),
    ("کوژراو", "casualty_toll"),
    ("بریندار", "casualty_toll"),
    ("قوربانی", "casualty_toll"),
    ("بەرزبووەوە", "casualty_toll"),
    ("قتلی", "casualty_toll"),
    ("جرحی", "casualty_toll"),
    ("مصابین", "casualty_toll"),
    ("ارتفاع حصیله", "casualty_toll"),
    # Official statements, responses, confirmations & denials
    ("official response", "official_response"),
    ("government response", "official_response"),
    ("official statement", "official_response"),
    ("condemned", "official_response"),
    ("confirmed", "confirmation_denial"),
    ("denies", "confirmation_denial"),
    ("denied", "confirmation_denial"),
    ("وەڵامدانەوە", "official_response"),
    ("بەیاننامە", "official_response"),
    ("ڕاگەیاندراو", "official_response"),
    ("ئیدانەی", "official_response"),
    ("پشتڕاستی کردەوە", "confirmation_denial"),
    ("ڕەتیکردەوە", "confirmation_denial"),
    ("بیان رسمی", "official_response"),
    ("رد رسمی", "official_response"),
    ("ردت", "official_response"),
    ("اکد", "confirmation_denial"),
    ("نفی", "confirmation_denial"),
    # Retaliation, escalations & second waves
    ("retaliation", "retaliation_wave"),
    ("retaliatory", "retaliation_wave"),
    ("second wave", "retaliation_wave"),
    ("fresh strikes", "retaliation_wave"),
    ("new strikes", "retaliation_wave"),
    ("counterattack", "retaliation_wave"),
    ("هێرشی نوێ", "retaliation_wave"),
    ("شەپۆلی دووەم", "retaliation_wave"),
    ("تۆڵە", "retaliation_wave"),
    ("انتقام", "retaliation_wave"),
    ("موجة ثانیه", "retaliation_wave"),
    ("موجه ثانیه", "retaliation_wave"),
    ("ضربات جدیده", "retaliation_wave"),
    # Ceasefires, agreements, evacuations, legal/investigation breakthroughs
    ("ceasefire", "ceasefire_deal"),
    ("agreement reached", "ceasefire_deal"),
    ("truce", "ceasefire_deal"),
    ("arrested", "legal_investigation"),
    ("resigned", "legal_investigation"),
    ("investigation reveals", "legal_investigation"),
    ("evacuation", "emergency_action"),
    ("declared emergency", "emergency_action"),
    ("ئاگربەست", "ceasefire_deal"),
    ("دەستگیرکرا", "legal_investigation"),
    ("دەستی لەکارکێشایەوە", "legal_investigation"),
    ("ئەنجامی لێکۆڵینەوە", "legal_investigation"),
    ("وقف اطلاق النار", "ceasefire_deal"),
    ("اعتقال", "legal_investigation"),
    ("استقاله", "legal_investigation"),
    ("نتائج التحقیق", "legal_investigation"),
)

_ACUTE_EMERGENCY_HINTS_RE = re.compile(
    r"(retaliat|second\s+wave|fresh\s+strikes|airstrike|missile|explosion|assassination|"
    r"ceasefire|death\s+toll|کوژراو|بریندار|تەقینەوە|مووشەک|ئاگربەست|ضربات|انفجار)",
    re.IGNORECASE,
)

_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_DIGIT_TRANSLATION = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


@dataclass
class DedupResult:
    """
    Outcome of zero-API three-way event classification & deduplication:
      - classification='NEW_STORY' (is_duplicate=False, thread_root_message_id=None)
      - classification='THREAD_UPDATE' (is_duplicate=False, thread_root_message_id=<root_msg_id>)
      - classification='DUPLICATE' (is_duplicate=True, thread_root_message_id=None)
    """
    is_duplicate: bool
    matched_id: Optional[int] = None
    reason: str = ""
    stage: str = "none"
    used_fallback: bool = False
    matched_title: str = ""
    classification: str = OUTCOME_NEW_STORY
    thread_root_message_id: Optional[int] = None
    delta_reason: str = ""


def normalize_url(url: str) -> str:
    """Canonicalize an article URL (strip utm_*, fbclid, ref, fragments, slashes, www./m.)."""
    return Article.canonicalize_url(url) if url else ""


_DEDUP_URL_RE = re.compile(r"(?:https?://\S+|(?:t|telegram)\.me/\S+)", re.IGNORECASE)
_DEDUP_HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,}\b")
_DEDUP_VIA_RE = re.compile(r"(?:[—–\-]+\s*via\b[^\n]*|\(\s*via\b[^)]*\))", re.IGNORECASE)
_DEDUP_SOURCE_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:source|sources|via|سەرچاوە|المصدر)\s*[:：\-–—]\s*[^\n]*",
    re.IGNORECASE,
)


def normalize_arabic_kurdish_text(text: str) -> str:
    """
    Normalize English, Arabic, Persian & Central Kurdish (Sorani) text consistently:
      - Strip URLs, @channel handles, '— via ...', and 'Source:' lines
      - Lowercase ASCII letters & normalize Arabic-Indic / Persian numerals to ASCII digits
      - Strip Arabic diacritics (tashkeel) and tatweel
      - Unify أ/إ/آ/ٱ -> ا, ة/ه -> ە, ي/ى/ێ -> ی, ك -> ک
      - Strip emojis/punctuation and collapse extra whitespace
    """
    if not text:
        return ""
    t = _DEDUP_SOURCE_LINE_RE.sub(" ", text)
    t = _DEDUP_VIA_RE.sub(" ", t)
    t = _DEDUP_URL_RE.sub(" ", t)
    t = _DEDUP_HANDLE_RE.sub(" ", t)
    t = t.lower().translate(_DIGIT_TRANSLATION)
    t = _ARABIC_DIACRITICS_RE.sub("", t)
    t = (
        t.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ة", "ە")
        .replace("ه", "ە")
        .replace("ى", "ی")
        .replace("ي", "ی")
        .replace("ێ", "ی")
        .replace("ك", "ک")
    )
    cleaned = re.sub(r"[^\w\s\u0621-\u064A\u0671-\u06D5]", " ", t)
    return re.sub(r"\s+", " ", cleaned).strip()


# Normalize stopword and broad-context sets so post-normalization tokens always match
_STOPWORDS = {normalize_arabic_kurdish_text(w) for w in _STOPWORDS if normalize_arabic_kurdish_text(w)}
_SORANI_STOPWORDS = {normalize_arabic_kurdish_text(w) for w in _SORANI_STOPWORDS if normalize_arabic_kurdish_text(w)}
_BROAD_CONTEXT_TOKENS = {
    normalize_arabic_kurdish_text(w) for w in _BROAD_CONTEXT_TOKENS if normalize_arabic_kurdish_text(w)
}


_TOKEN_SYNONYM_MAP: dict[str, str] = {}
_MULTIWORD_LOC_WORDS: set[str] = set()
for _concept_name, _forms in _CONCEPT_GROUPS:
    for _form in _forms:
        _norm_form = normalize_arabic_kurdish_text(_form)
        for _key in (_form.lower(), _norm_form):
            if _key and " " not in _key:
                _TOKEN_SYNONYM_MAP[_key] = _concept_name
        if _concept_name.startswith("loc:") and " " in _norm_form:
            for _part in _norm_form.split():
                if len(_part) >= 2:
                    _MULTIWORD_LOC_WORDS.add(_part)


def _normalize_unicode_text(text: str) -> str:
    """Backward-compatible alias for Arabic/Kurdish normalization."""
    return normalize_arabic_kurdish_text(text)


_EXTRA_DEDUP_BREAKING_PREFIX_RE = re.compile(
    r"^\s*(?:[⚡🔴🚨💥🔥⚠️📌]+|\s)*(?:بهپهله|فوری|بەپەلە|عاجل|breaking(?:\s+news)?|just\s+in|urgent|alert|flash|developing|live)\s*(?:[|:：\-–—•]+|\s+)",
    re.IGNORECASE,
)


def strip_breaking_prefix_for_dedup(text: str) -> str:
    """
    Strip all leading breaking-news prefixes (`🔴`, `⚡`, `بەپەلە |`, `عاجل |`, `BREAKING:`, `JUST IN:`,
    `URGENT:`, `ALERT:`, etc.) before computing title similarity or deduplication tokens/fuzz scores.
    """
    if not text:
        return ""
    work = strip_leading_breaking_prefix(text)
    for _ in range(5):
        updated = _EXTRA_DEDUP_BREAKING_PREFIX_RE.sub("", work).strip()
        updated = strip_leading_breaking_prefix(updated)
        if updated == work:
            break
        work = updated
    return work


def _normalize_for_match(text: str) -> str:
    """Lowercase, strip leading breaking prefixes, and normalize Arabic/Kurdish variants for title similarity."""
    return normalize_arabic_kurdish_text(strip_breaking_prefix_for_dedup(text))


def _stem_token(tok: str) -> str:
    if len(tok) > 5 and tok.isascii():
        if tok.endswith("ies"):
            return tok[:-3] + "y"
        if tok.endswith("ing") or tok.endswith("ment"):
            pass
        elif tok.endswith("ed") and len(tok) > 5:
            return tok[:-2]
        elif tok.endswith("es") and len(tok) > 4:
            return tok[:-2]
        elif tok.endswith("s") and not tok.endswith("ss") and len(tok) > 4:
            return tok[:-1]
    return tok


def _tokenize_content(text: str, extra_stopwords: Optional[set[str]] = None) -> set[str]:
    norm = _normalize_unicode_text(strip_breaking_prefix_for_dedup(text))
    stops = _STOPWORDS if extra_stopwords is None else (_STOPWORDS | extra_stopwords)
    tokens: set[str] = set()
    for raw in norm.split():
        if raw in stops or len(raw) <= 2:
            continue
        stemmed = _stem_token(raw)
        if stemmed not in stops:
            tokens.add(stemmed)
    return tokens


def _tokenize_sorani(text: str) -> set[str]:
    """Tokenize Sorani Kurdish text stripped of breaking prefixes and generic Kurdish stopwords."""
    norm = normalize_arabic_kurdish_text(strip_breaking_prefix_for_dedup(text))
    tokens: set[str] = set()
    for raw in norm.split():
        if raw in _SORANI_STOPWORDS or raw in _STOPWORDS or len(raw) <= 2:
            continue
        tokens.add(raw)
    return tokens


def _char_ngrams(text: str, n: int = 4) -> set[str]:
    compact = re.sub(r"\s+", "", text or "")
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i: i + n] for i in range(len(compact) - n + 1)}


def _expand_multilingual_token_forms(tokens: list[str]) -> set[str]:
    """
    Expand Arabic/Kurdish tokens with safe stem variants (Arabic `ال`/`ب`/`و` prefixes,
    Sorani Kurdish izafa/indefinite/plural suffixes `-ی`, `-ێک`, `-ەکە`, `-ەکان`)
    so inflected newsroom forms like `فڕۆکەخانەی` or `درۆنێک` match canonical concepts.
    """
    forms: set[str] = set()
    sorani_suffixes = ("ەکانی", "ەکان", "ەکەی", "ەکە", "ێکی", "ێک", "یی", "ی")
    arabic_prefixes = ("وال", "بال", "لال", "ال", "ب", "و")
    for tok in tokens:
        if not tok:
            continue
        forms.add(tok)
        if tok.isascii() or len(tok) < 4:
            continue
        for suf in sorani_suffixes:
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                forms.add(tok[: -len(suf)])
        for pref in arabic_prefixes:
            if tok.startswith(pref) and len(tok) - len(pref) >= 3:
                stem = tok[len(pref):]
                forms.add(stem)
                for suf in ("ی", "ه"):
                    if stem.endswith(suf) and len(stem) - len(suf) >= 3:
                        forms.add(stem[: -len(suf)])
    return forms


def _extract_event_concepts(text: str) -> tuple[set[str], set[str], set[str]]:
    """
    Extract (place_or_actor_concepts, action_concepts, proper_entities_or_numbers)
    using zero-API multilingual canonical mapping.
    """
    norm = _normalize_unicode_text(text)
    padded = f" {norm} "
    token_forms = _expand_multilingual_token_forms(norm.split())
    places: set[str] = set()
    actions: set[str] = set()

    for concept, forms in _CONCEPT_GROUPS:
        matched = False
        for form in forms:
            norm_form = _normalize_unicode_text(form)
            if " " in norm_form:
                if f" {norm_form} " in padded:
                    matched = True
                    break
            elif norm_form in token_forms:
                matched = True
                break
        if matched:
            if concept.startswith("loc:"):
                places.add(concept)
            else:
                actions.add(concept)

    entities: set[str] = set()
    for cap in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", text or ""):
        low = cap.lower()
        if (
            low not in _STOPWORDS
            and low not in _TOKEN_SYNONYM_MAP
            and low not in _MULTIWORD_LOC_WORDS
            and low not in _BROAD_CONTEXT_TOKENS
            and low not in _GENERIC_CONFLICT_TOKENS_RAW
        ):
            entities.add(low)
    for num in re.findall(r"\b\d{2,}\b", norm):
        entities.add(num)

    return places, actions, entities


_GENERIC_CONFLICT_TOKENS: set[str] = set()
for _gw in _GENERIC_CONFLICT_TOKENS_RAW:
    _ngw = normalize_arabic_kurdish_text(_gw)
    if _ngw:
        _GENERIC_CONFLICT_TOKENS.add(_ngw)
        _GENERIC_CONFLICT_TOKENS.add(_stem_token(_ngw))

# Supranational bodies that should never count as a shared sovereign country
_EXCLUDED_COUNTRY_GUARD_FLAGS: frozenset[str] = frozenset({"🇺🇳"})
# Global superpowers whose incidental mention in two unrelated regional theaters
# (e.g. Kuwait/US vs Russia/Ukraine/US) must not override disjoint local theater countries.
_GLOBAL_SUPERPOWER_FLAGS: frozenset[str] = frozenset({"🇺🇸", "🇪🇺"})

_LITERAL_FLAG_EMOJI_RE = re.compile(r"[\U0001F1E6-\U0001F1FF]{2}")
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_COUNTRY_GUARD_BOUNDARY_LEFT = r"(?<![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9\u200C])"
_COUNTRY_GUARD_BOUNDARY_RIGHT = r"(?![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9\u200C])"

# Extra Arabic/Sorani demonyms & regional spellings for strict country-guard accuracy
_EXTRA_COUNTRY_DEMONYM_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("🇰🇼", ("كويت", "كويتي", "كويتية", "الكويتي", "الكويتية", "الكويتيين", "کوەیتی", "کوێتی")),
    ("🇷🇺", ("روسي", "روسية", "الروسي", "الروسية", "الروس", "ڕووسی", "رووسی", "ڕووسییەکان", "رووسییەکان", "بيلغورود", "كورسك", "belgorod", "kursk", "crimea")),
    ("🇺🇦", ("أوكراني", "اوكراني", "أوكرانية", "اوكرانية", "الأوكراني", "الاوكراني", "الأوكرانية", "الاوكرانية", "ئۆکراینی", "ئۆکرانی", "خاركيف", "أوديسا", "kharkiv", "odesa", "odessa", "donetsk")),
    ("🇮🇷", ("إيراني", "ايراني", "إيرانية", "ايرانية", "الإيراني", "الايراني", "الإيرانية", "الايرانية", "ئێرانی", "ئێرانییەکان")),
    ("🇺🇸", ("أمريكي", "امريكي", "أمريكية", "امريكية", "الأمريكي", "الامريكي", "الأمريكية", "الامريكية", "ئەمریکی", "ئەمەریکی")),
    ("🇮🇱", ("إسرائيلي", "اسرائيلي", "إسرائيلية", "اسرائيلية", "الإسرائيلي", "الاسرائيلي", "الإسرائيلية", "الاسرائيلية", "ئیسرائیلی")),
    ("🇮🇶", ("عراقي", "عراقية", "العراقي", "العراقية", "عێراقی")),
    ("🇸🇾", ("سوري", "سورية", "السوري", "السورية", "سووری", "سوری")),
    ("🇱🇧", ("لبناني", "لبنانية", "اللبناني", "اللبنانية", "لوبنانی")),
    ("🇵🇸", ("فلسطيني", "فلسطينية", "الفلسطيني", "الفلسطينية", "فەلەستینی")),
    ("🇾🇪", ("يمني", "يمنية", "اليمني", "اليمنية", "یەمەنی")),
    ("🇸🇦", ("سعودي", "السعودي", "سعودی", "سعوودی")),
    ("🇦🇪", ("إماراتي", "اماراتي", "إماراتية", "الإماراتي", "الإماراتية", "ئیماراتی")),
    ("🇶🇦", ("قطري", "قطرية", "القطري", "القطرية", "قەتەری")),
    ("🇧🇭", ("بحريني", "بحرينية", "البحريني", "البحرينية", "بەحرەینی")),
    ("🇴🇲", ("عماني", "عمانية", "العماني", "العمانية", "عومانی")),
    ("🇯🇴", ("أردني", "اردني", "أردنية", "الأردني", "الأردنية", "ئوردنی")),
    ("🇪🇬", ("مصري", "مصرية", "المصري", "المصرية", "میسری")),
    ("🇹🇷", ("تركي", "تركية", "التركي", "التركية", "تورکی")),
)

_COMPILED_EXTRA_COUNTRY_MATCHERS: list[tuple[str, re.Pattern[str]]] = [
    (
        flag,
        re.compile(
            "|".join(
                rf"{_COUNTRY_GUARD_BOUNDARY_LEFT}{re.escape(term)}{_COUNTRY_GUARD_BOUNDARY_RIGHT}"
                for term in sorted(terms, key=len, reverse=True)
            ),
            re.IGNORECASE,
        ),
    )
    for flag, terms in _EXTRA_COUNTRY_DEMONYM_SPECS
]


def _extract_guard_text_parts(obj: Any) -> tuple[str, str, str]:
    """Return `(titles, summaries, event_meta)` text tuple from an Article, dict, PublishedEvent, or str."""
    if obj is None:
        return "", "", ""
    if isinstance(obj, str):
        return obj, "", ""
    if isinstance(obj, dict):
        titles = " ".join(
            p for p in (obj.get("original_title") or "", obj.get("translated_title") or "") if p
        )
        summaries = " ".join(
            p[:320] for p in (obj.get("original_summary") or "", obj.get("translated_summary") or "") if p
        )
        ev_key, ev_ents = unpack_event_metadata(
            obj.get("named_entities", ""),
            obj.get("event_key", ""),
            obj.get("event_entities"),
        )
        meta = " ".join(
            p for p in (ev_key.replace("_", " "), " ".join(e.replace("_", " ") for e in ev_ents)) if p
        )
        return titles, summaries, meta
    if hasattr(obj, "rendered_text") and not hasattr(obj, "original_title"):
        rendered = _HTML_TAG_STRIP_RE.sub(" ", getattr(obj, "rendered_text", "") or "")
        ck = (getattr(obj, "canonical_event_key", "") or "").strip()
        meta = ck[3:].replace("_", " ") if ck.startswith("ek:") else ""
        return rendered, "", meta
    titles = " ".join(
        p for p in (getattr(obj, "original_title", "") or "", getattr(obj, "translated_title", "") or "") if p
    )
    summaries = " ".join(
        p[:320] for p in (getattr(obj, "original_summary", "") or "", getattr(obj, "translated_summary", "") or "") if p
    )
    ev_key, ev_ents = unpack_event_metadata(
        getattr(obj, "named_entities", ""),
        getattr(obj, "event_key", ""),
        getattr(obj, "event_entities", None),
    )
    meta = " ".join(
        p for p in (ev_key.replace("_", " "), " ".join(e.replace("_", " ") for e in ev_ents)) if p
    )
    return titles, summaries, meta


@lru_cache(maxsize=1024)
def _extract_post_countries_cached(raw: str) -> frozenset[str]:
    from processing.content_formatter import _FLAG_OUTLET_DATELINE_STRIP_RE, _extract_flags_from_text

    countries: set[str] = set()
    for emoji_flag in _LITERAL_FLAG_EMOJI_RE.findall(raw):
        if emoji_flag not in _EXCLUDED_COUNTRY_GUARD_FLAGS:
            countries.add(emoji_flag)

    for kw_flag in _extract_flags_from_text(raw, max_flags=16):
        if kw_flag not in _EXCLUDED_COUNTRY_GUARD_FLAGS:
            countries.add(kw_flag)

    dateline_clean = _FLAG_OUTLET_DATELINE_STRIP_RE.sub(" ", raw)
    for flag, pat in _COMPILED_EXTRA_COUNTRY_MATCHERS:
        if flag not in countries and pat.search(dateline_clean):
            countries.add(flag)

    return frozenset(countries)


def extract_post_countries(obj: Any) -> set[str]:
    """
    Deterministically extract all detected country/region flag codes from an Article,
    history dict, PublishedEvent, or raw text across English, Arabic, Sorani Kurdish,
    and literal Unicode flag emojis (stripping newsroom outlet datelines first).
    """
    titles, summaries, meta = _extract_guard_text_parts(obj)
    raw = " ".join(p for p in (titles, summaries, meta) if p).strip()
    if not raw:
        return set()
    return set(_extract_post_countries_cached(raw))


_IRAQ_KURDISTAN_COMPATIBLE_FLAGS: frozenset[str] = frozenset({"☀️", "🇮🇶"})


def _has_disjoint_theater_countries(cand: Any, ref: Any) -> tuple[bool, str]:
    """
    Return `(is_mismatch, reason)` when two items target disjoint countries/theaters.
    Checks both full text (titles + summaries + event_meta) and headlines independently so
    a passing background mention (e.g. 'Iran' in the body of a Cuba-strike story) never
    masks a clear target-country mismatch between the two headlines.
    """
    cand_countries = extract_post_countries(cand)
    ref_countries = extract_post_countries(ref)
    if cand_countries and ref_countries:
        if cand_countries.isdisjoint(ref_countries):
            return (
                True,
                f"country_mismatch:{','.join(sorted(cand_countries))}!={','.join(sorted(ref_countries))}",
            )
        cand_theater = cand_countries - _GLOBAL_SUPERPOWER_FLAGS
        ref_theater = ref_countries - _GLOBAL_SUPERPOWER_FLAGS
        if cand_theater and ref_theater and cand_theater.isdisjoint(ref_theater):
            return (
                True,
                f"theater_country_mismatch:{','.join(sorted(cand_theater))}!={','.join(sorted(ref_theater))}",
            )

    cand_titles, _, _ = _extract_guard_text_parts(cand)
    ref_titles, _, _ = _extract_guard_text_parts(ref)
    cand_title_theater = extract_post_countries(cand_titles) - _GLOBAL_SUPERPOWER_FLAGS
    ref_title_theater = extract_post_countries(ref_titles) - _GLOBAL_SUPERPOWER_FLAGS
    if (
        cand_title_theater
        and ref_title_theater
        and cand_title_theater.isdisjoint(ref_title_theater)
        and not ((cand_title_theater | ref_title_theater) <= _IRAQ_KURDISTAN_COMPATIBLE_FLAGS)
    ):
        return (
            True,
            f"theater_country_mismatch:{','.join(sorted(cand_title_theater))}!={','.join(sorted(ref_title_theater))}",
        )

    return False, ""


def has_country_mismatch(cand: Any, ref: Any) -> bool:
    """
    Hard country/theater guard: returns True when both posts have detected countries/flags
    and share ZERO countries in common (or zero local theater countries in common when both
    involve distinct regional theaters alongside a global superpower like US/EU, or when
    headlines target disjoint theater countries).
    """
    is_mismatch, _ = _has_disjoint_theater_countries(cand, ref)
    return is_mismatch


def has_country_mismatch_texts(text_a: str, text_b: str) -> bool:
    """Convenience hard country mismatch check for two raw title/text strings."""
    return has_country_mismatch(text_a, text_b)


def _is_generic_conflict_token(tok: str) -> bool:
    """Return True if `tok` (or its stem / Sorani-Arabic base form) is a generic conflict/news term."""
    if not tok or tok.isdigit():
        return True
    if tok in _GENERIC_CONFLICT_TOKENS or tok in _STOPWORDS or tok in _SORANI_STOPWORDS or tok in _BROAD_CONTEXT_TOKENS:
        return True
    if _stem_token(tok) in _GENERIC_CONFLICT_TOKENS:
        return True
    if not tok.isascii() and len(tok) >= 4:
        extra_forms = set(_expand_multilingual_token_forms([tok]))
        for suf in ("ەکاندا", "ەکەدا", "یەوە", "ەوە", "یدا", "دا"):
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                stem = tok[: -len(suf)]
                extra_forms.add(stem)
                extra_forms.update(_expand_multilingual_token_forms([stem]))
        for form in extra_forms:
            if form in _GENERIC_CONFLICT_TOKENS or form in _SORANI_STOPWORDS or form in _BROAD_CONTEXT_TOKENS:
                return True
    return False


def _extract_concrete_anchor_tokens(text: str) -> set[str]:
    """Extract non-generic entity/location/topic tokens suitable as event-threading anchors."""
    if not text:
        return set()
    raw_tokens = _tokenize_content(text) | _tokenize_sorani(text)
    return {tok for tok in raw_tokens if len(tok) >= 3 and not _is_generic_conflict_token(tok)}


def check_threading_country_and_entity_guard(cand: Any, ref: Any) -> tuple[bool, str]:
    """
    Strict two-layer Story Threading / Event Match guard:
      1. Hard country/region gate: NEVER match or reply when both posts have detected
         countries/flags and share zero countries (or zero local theater countries) in common.
      2. Generic conflict-word guard: Generic war/conflict terms alone (drone, missile,
         air defense, strike, attack, درۆن, مووشەک, هێرش, بەرگری, etc.) are NEVER
         sufficient without a matching country, city/location concept, or concrete named entity.
    """
    is_mismatch, mismatch_reason = _has_disjoint_theater_countries(cand, ref)
    if is_mismatch:
        return False, mismatch_reason

    cand_countries = extract_post_countries(cand)
    ref_countries = extract_post_countries(ref)

    shared_countries = cand_countries & ref_countries
    if shared_countries:
        return True, f"shared_country:{','.join(sorted(shared_countries))}"

    cand_text = " ".join(p for p in _extract_guard_text_parts(cand) if p)
    ref_text = " ".join(p for p in _extract_guard_text_parts(ref) if p)

    cand_places, _, _ = _extract_event_concepts(cand_text)
    ref_places, _, _ = _extract_event_concepts(ref_text)
    shared_places = cand_places & ref_places
    if shared_places:
        return True, f"shared_place:{','.join(sorted(shared_places))}"

    cand_anchors = _extract_concrete_anchor_tokens(cand_text)
    ref_anchors = _extract_concrete_anchor_tokens(ref_text)
    shared_anchors = cand_anchors & ref_anchors
    if shared_anchors:
        return True, f"shared_entity:{','.join(sorted(shared_anchors)[:3])}"

    return False, "generic_conflict_terms_only_without_country_or_entity"

# Generic-only concepts/tokens that MUST NEVER alone produce a cross-language canonical key
_BROAD_LOCATION_CONCEPTS: frozenset[str] = frozenset({
    "loc:baghdad_iraq",
    "loc:iran",
    "loc:israel",
    "loc:usa",
    "loc:syria",
    "loc:turkey",
    "loc:russia",
    "loc:ukraine",
    "loc:kurdistan",
})
_BROAD_ACTION_CONCEPTS: frozenset[str] = frozenset({
    "act:strike_explosion",
    "act:summit_talks",
})
_GENERIC_ACTION_CONCEPTS: frozenset[str] = frozenset({
    "act:strike_explosion",
    "act:missile_drone",
    "act:air_ops",
    "act:summit_talks",
})
_GENERIC_EVENT_KEY_TOKENS: frozenset[str] = frozenset({
    "iraq", "iraqi", "iran", "iranian", "israel", "israeli", "usa", "us", "american",
    "syria", "syrian", "turkey", "turkish", "russia", "russian", "ukraine", "ukrainian",
    "kurdistan", "baghdad", "tehran", "washington", "military", "army", "forces",
    "government", "attack", "attacks", "strike", "strikes", "president", "minister",
    "official", "officials", "news", "breaking", "update", "report", "conflict", "war",
    "security", "region", "regional", "statement", "talks", "meeting",
    "drone", "drones", "uav", "missile", "missiles", "rocket", "rockets", "ballistic",
    "air", "defense", "defenses", "defence", "airstrike", "airstrikes", "raid", "siren", "sirens",
    "intercept", "intercepted", "interception", "explosion", "explosions", "alert", "warning",
})


def compute_canonical_event_key(
    *,
    title: str = "",
    summary: str = "",
    translated_title: str = "",
    translated_summary: str = "",
    event_key: str = "",
    event_entities: Optional[list[str]] = None,
) -> str:
    """
    Compute a deterministic, cross-language canonical event identity across
    English, Arabic, and Central Kurdish (Sorani) without extra LLM calls.

    Anti-collision safeguards:
      - Never merges unrelated stories on generic terms alone (e.g. Iraq/Iran/Military/Attack/President).
      - Requires either a specific normalized `event_key` (>=2 meaningful tokens with a specific discriminator)
        OR a specific cross-language concept signature combining concrete location/target + specific action.
      - Returns `""` when text is too generic to assign a safe cross-language identity.
    """
    norm_ek = normalize_event_key(event_key)
    if norm_ek:
        ek_tokens = [t for t in norm_ek.split("_") if len(t) >= 2 and t not in _STOPWORDS]
        specific_ek = [t for t in ek_tokens if t not in _GENERIC_EVENT_KEY_TOKENS]
        if len(ek_tokens) >= 2 and (len(specific_ek) >= 1 or len(ek_tokens) >= 3):
            return f"ek:{norm_ek}"

    combined_parts = [
        (title or "").strip(),
        (translated_title or "").strip(),
        (summary or "").strip()[:240],
        (translated_summary or "").strip()[:240],
        " ".join(normalize_event_entities(event_entities or [])),
    ]
    combined = " ".join(p for p in combined_parts if p)
    if not combined:
        return ""

    places, actions, _ = _extract_event_concepts(combined)
    if not places or not actions:
        return ""

    # Normalize redundant broad strike cue when a specific kinetic method (missile/drone/airstrike) is present
    canonical_actions = set(actions)
    if ("act:missile_drone" in canonical_actions or "act:air_ops" in canonical_actions) and (
        "act:strike_explosion" in canonical_actions
    ):
        canonical_actions.discard("act:strike_explosion")

    specific_places = places - _BROAD_LOCATION_CONCEPTS
    specific_actions = canonical_actions - _BROAD_ACTION_CONCEPTS

    # Require concrete event discriminators so generic "Iraq attack" / "Iran military" never collide
    has_specific_discriminator = (
        bool(specific_places and canonical_actions)
        or bool(places and specific_actions)
        or (len(places) >= 2 and bool(specific_actions))
    )
    if not has_specific_discriminator:
        return ""

    # If a specific sub-national city/place (e.g. loc:erbil, loc:kirkuk) is present alongside
    # a broad country concept (e.g. loc:baghdad_iraq), anchor on the specific place(s) so
    # "Erbil airport drone" and "Erbil, Iraq airport drone" resolve identically.
    sig_places = sorted(specific_places)[:3] if specific_places else sorted(places)[:3]
    sig_actions = sorted(canonical_actions)[:3]
    signature = "|".join(sig_places + sig_actions)
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:20]
    return f"xev:{digest}"


def resolve_article_canonical_event_key(article: Article) -> str:
    """Resolve deterministic cross-language canonical event key for an `Article`."""
    return compute_canonical_event_key(
        title=getattr(article, "original_title", "") or "",
        summary=getattr(article, "original_summary", "") or "",
        translated_title=getattr(article, "translated_title", "") or "",
        translated_summary=getattr(article, "translated_summary", "") or "",
        event_key=getattr(article, "event_key", "") or "",
        event_entities=getattr(article, "event_entities", None),
    )


def _article_cluster_winner_key(article: Article) -> tuple:
    """
    Deterministic winner ranking within an in-batch near-duplicate cluster:
      1. Prefer a candidate with a valid `video_url`
      2. Highest media quality (video > image > text-only)
      3. Richest cleaned text length
      4. Earliest publication / discovery timestamp
    """
    has_video = bool((getattr(article, "video_url", "") or "").strip())
    has_album = len(getattr(article, "media_group", None) or []) >= 2
    has_image = bool((getattr(article, "image_url", "") or "").strip())
    media_rank = 0 if (has_video or has_album) else (1 if has_image else 2)
    text_len = len((getattr(article, "original_title", "") or "").strip()) + len(
        (getattr(article, "original_summary", "") or "").strip()
    )
    dt = parse_utc_timestamp(
        getattr(article, "publication_date", None) or getattr(article, "discovered_at", None)
    )
    ts = dt.timestamp() if dt is not None else float("inf")
    return (0 if (has_video or has_album) else 1, media_rank, -text_len, ts, int(getattr(article, "id", 0) or 0))


def _are_in_batch_duplicates(art_a: Article, art_b: Article) -> tuple[bool, str]:
    """
    Compare two candidate articles in the same batch across channels/languages.
    Requires either:
      - Matching non-empty canonical event key (`compute_canonical_event_key`), OR
      - At least `DEDUP_MIN_SPECIFIC_SIGNALS` (2) distinct specific signals (entity, number, place, action)
        with concept/token overlap, OR
      - High normalized lexical similarity (`>= DEDUP_HIGH_TEXT_SIMILARITY_THRESHOLD`) with >= 1 specific token.
    Never merges two stories on a single generic word like "سەرۆک" or "president".
    """
    guard_ok, _ = check_threading_country_and_entity_guard(art_a, art_b)
    if not guard_ok:
        return False, ""

    min_signals = int(getattr(config, "DEDUP_MIN_SPECIFIC_SIGNALS", 2))
    sim_thresh = float(getattr(config, "DEDUP_IN_BATCH_SIMILARITY_THRESHOLD", 0.68))
    high_sim_thresh = float(getattr(config, "DEDUP_HIGH_TEXT_SIMILARITY_THRESHOLD", 0.80))

    key_a = resolve_article_canonical_event_key(art_a)
    key_b = resolve_article_canonical_event_key(art_b)
    if key_a and key_b and key_a == key_b:
        return True, f"canonical_event_key={key_a}"

    raw_a = " ".join(
        p for p in (art_a.original_title, art_a.translated_title, (art_a.original_summary or "")[:300]) if p
    )
    raw_b = " ".join(
        p for p in (art_b.original_title, art_b.translated_title, (art_b.original_summary or "")[:300]) if p
    )
    norm_title_a = _normalize_for_match(art_a.translated_title or art_a.original_title or "")
    norm_title_b = _normalize_for_match(art_b.translated_title or art_b.original_title or "")
    if not norm_title_a or not norm_title_b:
        return False, ""

    toks_a = _tokenize_content(raw_a) - _SORANI_STOPWORDS - _BROAD_CONTEXT_TOKENS
    toks_b = _tokenize_content(raw_b) - _SORANI_STOPWORDS - _BROAD_CONTEXT_TOKENS
    shared_specific_tokens = toks_a & toks_b

    places_a, actions_a, ents_a = _extract_event_concepts(raw_a)
    places_b, actions_b, ents_b = _extract_event_concepts(raw_b)
    nums_a = _extract_numbers(raw_a)
    nums_b = _extract_numbers(raw_b)

    shared_places = places_a & places_b
    shared_actions = actions_a & actions_b
    shared_ents = ents_a & ents_b
    shared_nums = nums_a & nums_b

    specific_places = shared_places - _BROAD_LOCATION_CONCEPTS
    specific_actions = shared_actions - _BROAD_ACTION_CONCEPTS

    distinct_signals: set[str] = set()
    distinct_signals.update(specific_places)
    distinct_signals.update(specific_actions)
    distinct_signals.update(f"ent:{e}" for e in shared_ents)
    distinct_signals.update(f"num:{n}" for n in shared_nums)
    distinct_signals.update(f"tok:{t}" for t in shared_specific_tokens)

    title_sim = max(
        fuzz.ratio(norm_title_a, norm_title_b),
        fuzz.token_sort_ratio(norm_title_a, norm_title_b),
    ) / 100.0

    # High lexical similarity with at least 1 specific token (same language paraphrase)
    if title_sim >= high_sim_thresh and len(distinct_signals) >= 1:
        return True, f"high_text_sim={title_sim:.2f}"

    # Moderate similarity + >= 2 distinct specific signals
    if title_sim >= sim_thresh and len(distinct_signals) >= min_signals:
        return True, f"sim={title_sim:.2f},signals={len(distinct_signals)}"

    # Cross-language event match: shared place + shared action + >= 2 distinct specific signals
    if shared_places and shared_actions and len(distinct_signals) >= min_signals:
        return True, f"cross_lang_signals={','.join(sorted(distinct_signals)[:4])}"

    # Shared concrete number + shared place or action (e.g. "40 cruise missiles" in EN/AR/Sorani)
    if shared_nums and (shared_places or shared_actions) and len(distinct_signals) >= min_signals:
        return True, f"num_event={','.join(sorted(shared_nums)[:2])}"

    return False, ""


def deduplicate_in_batch_clusters(
    articles: list[Article],
) -> tuple[list[Article], list[tuple[Article, Article, str]]]:
    """
    Cluster near-duplicate candidates in the same cycle across channels/languages BEFORE
    translation and publishing. Keeps exactly ONE winner per cluster (video_url > image_url >
    richest text > earliest post) and returns `(winners, [(dropped, winner, reason), ...])`.
    Logs every collapsed cluster at INFO with winner + dropped IDs.
    """
    n = len(articles)
    if n <= 1:
        return list(articles), []

    parent = list(range(n))
    edge_reasons: dict[tuple[int, int], str] = {}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        for j in range(i + 1, n):
            matched, reason = _are_in_batch_duplicates(articles[i], articles[j])
            if matched:
                _union(i, j)
                edge_reasons[(i, j)] = reason
                edge_reasons[(j, i)] = reason

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(_find(i), []).append(i)

    winners: list[Article] = []
    dropped_records: list[tuple[Article, Article, str]] = []

    for members in clusters.values():
        if len(members) == 1:
            winners.append(articles[members[0]])
            continue
        winner_idx = min(members, key=lambda idx: _article_cluster_winner_key(articles[idx]))
        winner_art = articles[winner_idx]
        winners.append(winner_art)
        dropped_ids: list[str] = []
        for idx in members:
            if idx == winner_idx:
                continue
            dropped_art = articles[idx]
            # Strictly never copy/transplant video_url, media_group, or image_url from a dropped
            # duplicate onto the winner: each published article must use only its own original media.
            reason = edge_reasons.get((winner_idx, idx)) or "in_batch_osint_cluster_duplicate"
            dropped_records.append((dropped_art, winner_art, reason))
            dropped_ids.append(str(dropped_art.id if dropped_art.id is not None else dropped_art.source_name))
        logger.info(
            "[IN-BATCH DEDUP CLUSTER] Winner=%s (%s, has_video=%s) kept; dropped=%s (%d duplicate(s))",
            winner_art.id if winner_art.id is not None else winner_art.original_url[:40],
            winner_art.source_name,
            bool(getattr(winner_art, "video_url", None)),
            ",".join(dropped_ids),
            len(dropped_ids),
        )

    return winners, dropped_records


def _extract_numbers(text: str) -> set[str]:
    """Extract normalized meaningful numeric figures (excluding pure calendar years)."""
    norm = normalize_arabic_kurdish_text(text)
    nums: set[str] = set()
    for tok in re.findall(r"\b\d+\b", norm):
        if len(tok) == 4 and 2020 <= int(tok) <= 2035:
            continue
        nums.add(tok)
    return nums


def _extract_material_markers(norm_text: str) -> tuple[set[str], set[str]]:
    """Return `(matched_phrase_forms, matched_categories)` from normalized text."""
    padded = f" {norm_text} "
    forms: set[str] = set()
    cats: set[str] = set()
    for raw_phrase, cat in _MATERIAL_DEV_MARKERS:
        p = normalize_arabic_kurdish_text(raw_phrase)
        if not p:
            continue
        if " " in p:
            if f" {p} " in padded:
                forms.add(p)
                cats.add(cat)
        elif p in padded.split():
            forms.add(p)
            cats.add(cat)
    return forms, cats


def _reference_display_title(item: dict[str, Any]) -> str:
    return (
        (item.get("translated_title") or "").strip()
        or (item.get("original_title") or "").strip()
        or f"#{item.get('id', '?')}"
    )


class SemanticDeduplicator:
    """
    Zero-API cross-source & cross-language event deduplicator & Live Event Threader:
      - Classifies candidates cleanly into NEW_STORY | THREAD_UPDATE | DUPLICATE
      - Enforces active 24h window, 3-update thread cap, 20m cooldown (breaking bypass),
        and deterministic material factual delta verification without extra Gemini calls.
    """

    def __init__(
        self,
        db: Database,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        window_hours: Optional[int] = None,
        fast_threshold: float = 0.60,
        semantic_threshold: float = 0.52,
        max_candidates: int = 25,
        base_backoff: float = 0.0,
    ) -> None:
        self._db = db
        self._window_hours = window_hours if window_hours is not None else config.DEDUP_HISTORY_HOURS
        self._fast_threshold = fast_threshold
        self._semantic_threshold = semantic_threshold
        self._max_candidates = max_candidates
        self.uses_gemini = False

    async def cleanup(self) -> None:
        """No-op cleanup (no external API session held)."""
        return None

    async def _load_history(
        self, recent_history: Optional[list[dict[str, Any]]] = None
    ) -> list[dict[str, Any]]:
        if recent_history is not None:
            return list(recent_history)
        return await self._db.get_recent_published_headlines(hours=self._window_hours)

    @staticmethod
    def _compute_title_similarity(title_a: str, title_b: str) -> float:
        """Return normalized [0.0, 1.0] lexical similarity between two titles."""
        norm_a = _normalize_for_match(title_a)
        norm_b = _normalize_for_match(title_b)
        if not norm_a or not norm_b:
            return 0.0
        ratio_seq = fuzz.ratio(norm_a, norm_b) / 100.0
        ratio_tok = fuzz.token_sort_ratio(norm_a, norm_b) / 100.0
        return max(ratio_seq, ratio_tok)

    def _fast_similarity_check(
        self,
        article: Article,
        recent_headlines: list[dict[str, Any]],
    ) -> Optional[tuple[dict[str, Any], float, str]]:
        """Stage A: zero-cost normalized headline similarity check (>= 0.60)."""
        candidate_titles = [
            t for t in (article.original_title, article.translated_title) if t and t.strip()
        ]
        if not candidate_titles:
            return None

        best_score = 0.0
        best_item: Optional[dict[str, Any]] = None
        now_utc = datetime.now(timezone.utc)
        thread_window_hours = float(getattr(config, "EVENT_THREAD_WINDOW_HOURS", 24.0))

        for item in recent_headlines:
            if article.id is not None and item.get("id") == article.id:
                continue
            guard_ok, _ = check_threading_country_and_entity_guard(article, item)
            if not guard_ok:
                continue
            ref_dt = parse_utc_timestamp(item.get("published_at") or item.get("discovered_at"))
            ref_age_hours = (
                max(0.0, (now_utc - ref_dt).total_seconds() / 3600.0)
                if ref_dt is not None
                else None
            )
            item_threshold = (
                max(self._fast_threshold, 0.75)
                if ref_age_hours is not None and ref_age_hours > thread_window_hours
                else self._fast_threshold
            )
            ref_titles = [
                t for t in (item.get("original_title", ""), item.get("translated_title", ""))
                if t and t.strip()
            ]
            for cand in candidate_titles:
                for ref in ref_titles:
                    sim = self._compute_title_similarity(cand, ref)
                    if sim < item_threshold:
                        continue
                    # Two distinct statements by the same official often share a long
                    # breaking/speaker prefix (e.g. "عاجل | رئيس مجلس الوزراء العراقي:");
                    # require substantive overlap on the remainder when overall sim < 0.78.
                    if sim < 0.78:
                        cand_toks = _normalize_for_match(cand).split()
                        ref_toks = _normalize_for_match(ref).split()
                        common_len = 0
                        for ct, rt in zip(cand_toks, ref_toks):
                            if ct == rt:
                                common_len += 1
                            else:
                                break
                        if common_len >= 3:
                            cand_tail = " ".join(cand_toks[common_len:])
                            ref_tail = " ".join(ref_toks[common_len:])
                            if cand_tail and ref_tail:
                                tail_sim = self._compute_title_similarity(cand_tail, ref_tail)
                                if tail_sim < 0.45:
                                    continue
                    if sim > best_score:
                        best_score = sim
                        best_item = item

        if best_item is not None and best_score >= self._fast_threshold:
            matched_title = _reference_display_title(best_item)
            return best_item, best_score, f"Fast title similarity {best_score:.2f} >= {self._fast_threshold:.2f} (matched '{matched_title[:80]}')"
        return None

    def _event_key_and_entities_match_item(
        self,
        article: Article,
        recent_headlines: list[dict[str, Any]],
    ) -> Optional[tuple[dict[str, Any], str, str]]:
        """
        Compare Gemini-extracted canonical English `event_key` and `event_entities`
        against stored 48-72h history & same-cycle items (0 extra API calls).
        Returns `(matched_item, stage, detail_reason)` or None.
        """
        cand_key = normalize_event_key(getattr(article, "event_key", ""))
        cand_entities_list = normalize_event_entities(getattr(article, "event_entities", []))
        if not cand_key and not cand_entities_list:
            cand_key, cand_entities_list = unpack_event_metadata(
                getattr(article, "named_entities", ""),
                cand_key,
                cand_entities_list,
            )
        if not cand_key and not cand_entities_list:
            return None

        cand_key_tokens = {
            tok for tok in cand_key.split("_") if len(tok) >= 2 and tok not in _STOPWORDS
        }
        cand_entity_set = {
            tok for tok in cand_entities_list if len(tok) >= 2 and tok not in _STOPWORDS
        }
        if cand_key_tokens and len(cand_entity_set) < 2:
            cand_entity_set |= cand_key_tokens

        for item in recent_headlines:
            if article.id is not None and item.get("id") == article.id:
                continue
            guard_ok, _ = check_threading_country_and_entity_guard(article, item)
            if not guard_ok:
                continue
            ref_key, ref_entities_list = unpack_event_metadata(
                item.get("named_entities", ""),
                item.get("event_key", ""),
                item.get("event_entities"),
            )
            if not ref_key and not ref_entities_list:
                continue

            ref_key_tokens = {
                tok for tok in ref_key.split("_") if len(tok) >= 2 and tok not in _STOPWORDS
            }
            ref_entity_set = {
                tok for tok in ref_entities_list if len(tok) >= 2 and tok not in _STOPWORDS
            }
            if ref_key_tokens and len(ref_entity_set) < 2:
                ref_entity_set |= ref_key_tokens

            matched_title = _reference_display_title(item)

            if cand_key and ref_key:
                if cand_key == ref_key and len(cand_key_tokens) >= 2:
                    return (
                        item,
                        "event_key",
                        f"Exact event_key match '{cand_key}' (matched '{matched_title[:80]}')",
                    )
                if cand_key_tokens and ref_key_tokens:
                    shared_k = cand_key_tokens & ref_key_tokens
                    shared_k_specific = shared_k - _BROAD_CONTEXT_TOKENS - _GENERIC_CONFLICT_TOKENS
                    k_jaccard = len(shared_k) / max(1, len(cand_key_tokens | ref_key_tokens))
                    k_contain = len(shared_k) / max(1, min(len(cand_key_tokens), len(ref_key_tokens)))
                    if (
                        (k_jaccard >= 0.65 and len(shared_k_specific) >= 1)
                        or (k_jaccard >= 0.58 and len(shared_k_specific) >= 2)
                        or (k_contain >= 0.75 and len(shared_k_specific) >= 2)
                    ):
                        return (
                            item,
                            "event_key",
                            f"Event key match '{cand_key}' ~ '{ref_key}' (jaccard={k_jaccard:.2f}; matched '{matched_title[:80]}')",
                        )

            if cand_entity_set and ref_entity_set:
                shared_e = cand_entity_set & ref_entity_set
                shared_e_specific = shared_e - _BROAD_CONTEXT_TOKENS - _GENERIC_CONFLICT_TOKENS
                e_jaccard = len(shared_e) / max(1, len(cand_entity_set | ref_entity_set))
                if (len(shared_e) >= 3 or e_jaccard >= 0.55) and (
                    len(shared_e_specific) >= 1 or e_jaccard >= 0.85
                ):
                    return (
                        item,
                        "event_entities",
                        f"Event entities overlap ({len(shared_e)} shared, jaccard={e_jaccard:.2f}: {','.join(sorted(shared_e)[:4])}; matched '{matched_title[:80]}')",
                    )

        return None

    def _local_semantic_match_item(
        self,
        article: Article,
        recent_headlines: list[dict[str, Any]],
    ) -> Optional[tuple[dict[str, Any], float, str]]:
        """
        Stage B (zero-API): Compare candidate title/summary against recent published
        headlines using token overlap, multilingual canonical entities/actions, and token-set ratio.
        """
        cand_text = " ".join(
            p for p in (article.original_title, article.translated_title, (article.original_summary or "")[:240])
            if p and p.strip()
        ).strip()
        if not cand_text:
            return None

        cand_tokens = _tokenize_content(f"{article.original_title or ''} {article.translated_title or ''}")
        cand_places, cand_actions, cand_entities = _extract_event_concepts(cand_text)
        cand_norm_title = _normalize_unicode_text(article.original_title or article.translated_title or "")
        cand_key = normalize_event_key(getattr(article, "event_key", ""))
        cand_ev_ents = set(normalize_event_entities(getattr(article, "event_entities", [])))

        best_score = 0.0
        best_item: Optional[dict[str, Any]] = None
        best_detail = ""
        now_utc = datetime.now(timezone.utc)
        thread_window_hours = float(getattr(config, "EVENT_THREAD_WINDOW_HOURS", 24.0))

        for item in recent_headlines:
            if article.id is not None and item.get("id") == article.id:
                continue
            guard_ok, _ = check_threading_country_and_entity_guard(article, item)
            if not guard_ok:
                continue

            ref_key, ref_ev_ents_list = unpack_event_metadata(
                item.get("named_entities", ""),
                item.get("event_key", ""),
                item.get("event_entities"),
            )
            if cand_key and ref_key and cand_key != ref_key:
                cand_spec_ents = (cand_ev_ents | set(cand_key.split("_"))) - _BROAD_CONTEXT_TOKENS - _STOPWORDS
                ref_spec_ents = (set(ref_ev_ents_list) | set(ref_key.split("_"))) - _BROAD_CONTEXT_TOKENS - _STOPWORDS
                if cand_spec_ents and ref_spec_ents and not (cand_spec_ents & ref_spec_ents):
                    continue

            ref_title = " ".join(
                t for t in (item.get("original_title", ""), item.get("translated_title", ""))
                if t and t.strip()
            )
            ref_text = " ".join(
                t for t in (
                    ref_title,
                    (item.get("original_summary") or "")[:240],
                    (item.get("translated_summary") or "")[:240],
                )
                if t and t.strip()
            )
            if not ref_text:
                continue

            ref_tokens = _tokenize_content(ref_title or ref_text)
            ref_places, ref_actions, ref_entities = _extract_event_concepts(ref_text)
            ref_norm_title = _normalize_unicode_text(item.get("original_title", "") or item.get("translated_title", ""))

            shared_places = cand_places & ref_places
            shared_actions = cand_actions & ref_actions
            shared_entities = cand_entities & ref_entities
            shared_tokens = cand_tokens & ref_tokens
            shared_non_loc_tokens = {
                tok for tok in shared_tokens
                if not (_TOKEN_SYNONYM_MAP.get(tok, "").startswith("loc:"))
                and not _is_generic_conflict_token(tok)
            }

            token_overlap = (
                len(shared_tokens) / max(1, min(len(cand_tokens), len(ref_tokens)))
                if cand_tokens and ref_tokens
                else 0.0
            )
            token_jaccard = (
                len(shared_tokens) / max(1, len(cand_tokens | ref_tokens))
                if cand_tokens and ref_tokens
                else 0.0
            )
            token_set = (
                fuzz.token_set_ratio(cand_norm_title, ref_norm_title) / 100.0
                if cand_norm_title and ref_norm_title
                else 0.0
            )

            all_cand_concepts = cand_places | cand_actions | cand_entities
            all_ref_concepts = ref_places | ref_actions | ref_entities
            shared_concept_count = len(shared_places) + len(shared_actions) + len(shared_entities)
            concept_jaccard = (
                shared_concept_count / max(1, len(all_cand_concepts | all_ref_concepts))
                if (all_cand_concepts and all_ref_concepts)
                else 0.0
            )

            combined = (0.38 * token_overlap) + (0.32 * token_set) + (0.30 * concept_jaccard)

            shared_specific_places = shared_places - _BROAD_LOCATION_CONCEPTS
            shared_specific_actions = shared_actions - _GENERIC_ACTION_CONCEPTS
            shared_specific_entities = {
                e for e in shared_entities
                if not _is_generic_conflict_token(e) and e not in _BROAD_CONTEXT_TOKENS
            }
            cand_specific_places = cand_places - _BROAD_LOCATION_CONCEPTS
            ref_specific_places = ref_places - _BROAD_LOCATION_CONCEPTS
            if (
                cand_specific_places
                and ref_specific_places
                and cand_specific_places.isdisjoint(ref_specific_places)
            ):
                continue

            has_only_generic_anchors = (
                not shared_specific_places
                and not shared_specific_actions
                and not shared_specific_entities
            )
            if has_only_generic_anchors and token_jaccard == 0.0:
                continue

            has_specific_anchor = bool(
                shared_specific_places
                or len(shared_specific_entities) >= 2
                or (shared_places and len(shared_specific_entities) >= 1 and bool(shared_specific_actions))
            )
            has_real_text_overlap = bool(
                (token_jaccard >= 0.12 and len(shared_non_loc_tokens) >= 1)
                or (token_overlap >= 0.28 and len(shared_non_loc_tokens) >= 2)
                or (token_set >= 0.55 and len(shared_non_loc_tokens) >= 2)
            )
            concept_anchors = len(shared_places) + len(shared_actions) + (1 if len(shared_entities) >= 1 else 0)
            paraphrase_hit = bool(
                shared_actions
                and (concept_anchors >= 3 or token_overlap >= 0.28 or token_set >= 0.42)
                and (has_specific_anchor or (shared_places and has_real_text_overlap))
            )
            lexical_entity_hit = bool(
                len(shared_non_loc_tokens) >= 2
                and len(shared_tokens) >= 3
                and token_overlap >= 0.50
                and token_set >= 0.58
            )
            combined_hit = bool(
                combined >= self._semantic_threshold
                and (
                    len(shared_non_loc_tokens) >= 2
                    or (bool(shared_specific_places) and bool(shared_actions) and len(shared_tokens) >= 2)
                )
            )

            if paraphrase_hit or lexical_entity_hit or combined_hit:
                effective = max(combined, 0.72 if paraphrase_hit else combined)
                matched_anchor_set = shared_places | shared_actions | shared_entities
                # Guard 1: Never trigger a local cross-source duplicate match when there is only
                # <= 1 generic location/leader anchor (e.g., loc:baghdad_iraq alone) without
                # substantial lexical overlap (jaccard >= 0.25), so distinct statements sharing
                # only an official's title prefix are never collapsed together.
                if len(matched_anchor_set) <= 1 and has_only_generic_anchors and token_jaccard < 0.25:
                    continue
                # Guard 2: For references older than the 24h thread window, require much stronger
                # overlap (jaccard >= 0.25 OR score >= 0.75 with >= 2 distinct anchors) so distinct
                # statements by the same official are never blocked as stale repeats.
                ref_dt = parse_utc_timestamp(item.get("published_at") or item.get("discovered_at"))
                if ref_dt is not None:
                    ref_age_hours = max(0.0, (now_utc - ref_dt).total_seconds() / 3600.0)
                    if ref_age_hours > thread_window_hours:
                        if not (
                            token_jaccard >= 0.25
                            or (effective >= 0.75 and len(matched_anchor_set) >= 2)
                        ):
                            continue
                if effective > best_score:
                    best_score = effective
                    best_item = item
                    matched_anchors = sorted(matched_anchor_set)[:4]
                    best_detail = (
                        f"Local cross-source match (score={effective:.2f}, jaccard={token_jaccard:.2f}, "
                        f"anchors={','.join(matched_anchors) or 'tokens'})"
                    )

        if best_item is not None:
            matched_title = _reference_display_title(best_item)
            return best_item, best_score, f"{best_detail}; matched '{matched_title[:80]}'"
        return None

    @staticmethod
    def _resolve_thread_context(
        matched_item: dict[str, Any],
        combined_history: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], Optional[int], list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Walk up to the root post of a matched item and return:
        `(root_item, root_message_id, updates_in_thread, all_thread_items)`.
        """
        explicit_root_msg = matched_item.get("thread_root_message_id")
        matched_msg = matched_item.get("telegram_message_id")

        root_msg_id: Optional[int] = (
            int(explicit_root_msg)
            if explicit_root_msg is not None
            else (int(matched_msg) if matched_msg is not None else None)
        )

        root_item = matched_item
        if root_msg_id is not None:
            if explicit_root_msg is not None:
                for item in combined_history:
                    if (
                        item.get("telegram_message_id") == root_msg_id
                        and item.get("thread_root_message_id") is None
                    ):
                        root_item = item
                        break

            thread_items: list[dict[str, Any]] = []
            seen_ids: set[int] = set()
            for item in combined_history:
                is_root = item.get("telegram_message_id") == root_msg_id and item.get("thread_root_message_id") is None
                is_child = item.get("thread_root_message_id") == root_msg_id
                if is_root or is_child:
                    oid = id(item)
                    if oid not in seen_ids:
                        seen_ids.add(oid)
                        thread_items.append(item)
            if root_item and id(root_item) not in seen_ids:
                thread_items.append(root_item)

            updates = [it for it in thread_items if it.get("thread_root_message_id") == root_msg_id]
            return root_item, root_msg_id, updates, thread_items

        return matched_item, None, [], [matched_item]

    @staticmethod
    def _detect_material_delta(
        article: Article,
        thread_items: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        """
        Zero-API deterministic material-development detector comparing candidate against
        ALL existing posts in the active thread (root + any prior replies).
        Returns `(has_material_delta, delta_description)`.
        """
        cand_raw_parts = [
            article.original_title or "",
            article.original_summary or "",
            article.translated_title or "",
            article.translated_summary or "",
        ]
        cand_joined = " ".join(p for p in cand_raw_parts if p and p.strip())
        cand_norm = normalize_arabic_kurdish_text(cand_joined)
        if not cand_norm:
            return False, ""

        thread_raw_parts: list[str] = []
        cand_title_norm = normalize_arabic_kurdish_text(
            article.translated_title or article.original_title or ""
        )
        max_title_fuzz = 0.0
        for item in thread_items:
            t_parts = [
                item.get("original_title") or "",
                item.get("original_summary") or "",
                item.get("translated_title") or "",
                item.get("translated_summary") or "",
            ]
            thread_raw_parts.extend(p for p in t_parts if p and p.strip())
            ref_title_norm = normalize_arabic_kurdish_text(
                item.get("translated_title") or item.get("original_title") or ""
            )
            if cand_title_norm and ref_title_norm:
                max_title_fuzz = max(max_title_fuzz, fuzz.ratio(cand_title_norm, ref_title_norm) / 100.0)

        thread_joined = " ".join(thread_raw_parts)
        thread_norm = normalize_arabic_kurdish_text(thread_joined)

        # Reject near-verbatim headline copies unconditionally
        if max_title_fuzz >= 0.88:
            return False, ""

        # Check optional Gemini hint (0 extra API calls)
        update_type = (getattr(article, "update_type", "") or "").strip().lower()
        if update_type == "repeat_coverage":
            # Only trust concrete numeric changes if Gemini explicitly flagged repeat coverage
            update_type = ""

        # 1. Quantitative / casualty number deltas absent from earlier thread coverage
        cand_nums = _extract_numbers(cand_joined)
        thread_nums = _extract_numbers(thread_joined)
        new_nums = sorted(cand_nums - thread_nums)

        # 2. Material development markers (EN / Sorani / Arabic)
        cand_markers, cand_marker_cats = _extract_material_markers(cand_norm)
        thread_markers, thread_marker_cats = _extract_material_markers(thread_norm)
        new_markers = sorted(cand_markers - thread_markers)
        new_cats = sorted(cand_marker_cats - thread_marker_cats)

        # 3. Newly introduced proper/institutional English actors
        cand_actors = {
            m.lower()
            for m in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", cand_joined)
            if m.lower() not in _STOPWORDS and m.lower() not in _BROAD_CONTEXT_TOKENS
        }
        thread_actors = {
            m.lower()
            for m in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", thread_joined)
            if m.lower() not in _STOPWORDS and m.lower() not in _BROAD_CONTEXT_TOKENS
        }
        new_actors = sorted(cand_actors - thread_actors)

        # Avoid treating minor rephrase of the exact same title with 0 new facts as update
        if max_title_fuzz >= 0.80 and not new_nums and not new_cats:
            return False, ""

        reasons: list[str] = []
        if new_nums:
            reasons.append(f"new_figures={','.join(new_nums[:3])}")
        if new_cats or len(new_markers) >= 1:
            marker_lbl = ",".join((new_cats or new_markers)[:3])
            reasons.append(f"dev_signals={marker_lbl}")
        if update_type in _POSITIVE_UPDATE_TYPES:
            reasons.append(f"update_type={update_type}")
        if len(new_actors) >= 2 and (len(cand_markers) >= 1 or new_nums):
            reasons.append(f"new_actors={','.join(new_actors[:3])}")

        if reasons:
            return True, "; ".join(reasons)
        return False, ""

    def _classify_matched_event(
        self,
        article: Article,
        matched_item: dict[str, Any],
        combined_history: list[dict[str, Any]],
        match_stage: str,
        match_reason: str,
        *,
        allow_pending_cooldown: bool = False,
    ) -> DedupResult:
        """
        Apply the 4 strict anti-spam Threading Guardrails onto a matched event to classify it
        as DUPLICATE, THREAD_UPDATE, or NEW_STORY (when thread window expired with new facts).
        """
        matched_id = int(matched_item["id"]) if matched_item.get("id") is not None else None
        matched_title = _reference_display_title(matched_item)

        guard_ok, guard_reason = check_threading_country_and_entity_guard(article, matched_item)
        if not guard_ok:
            logger.info(
                "[THREAD GUARD] Blocked match between candidate and '%s' (%s)",
                matched_title[:80],
                guard_reason,
            )
            return DedupResult(
                is_duplicate=False,
                matched_id=None,
                reason=f"Blocked cross-country or generic-only thread match ({guard_reason})",
                stage="country_entity_guard",
                matched_title=matched_title,
                classification=OUTCOME_NEW_STORY,
                thread_root_message_id=None,
            )

        if not config.ENABLE_LIVE_EVENT_THREADING:
            return DedupResult(
                is_duplicate=True,
                matched_id=matched_id,
                reason=match_reason,
                stage=match_stage,
                matched_title=matched_title,
                classification=OUTCOME_DUPLICATE,
            )

        root_item, root_msg_id, updates_in_thread, thread_items = self._resolve_thread_context(
            matched_item, combined_history
        )
        root_title = _reference_display_title(root_item)

        if root_item is not matched_item:
            root_ok, root_guard_reason = check_threading_country_and_entity_guard(article, root_item)
            if not root_ok:
                logger.info(
                    "[THREAD GUARD] Blocked reply to thread root '%s' (%s)",
                    root_title[:80],
                    root_guard_reason,
                )
                return DedupResult(
                    is_duplicate=False,
                    matched_id=None,
                    reason=f"Blocked cross-country or generic-only thread root ({root_guard_reason})",
                    stage="country_entity_guard",
                    matched_title=root_title,
                    classification=OUTCOME_NEW_STORY,
                    thread_root_message_id=None,
                )

        has_delta, delta_reason = self._detect_material_delta(article, thread_items)

        # Check 1: Root window age (24h cap)
        now = datetime.now(timezone.utc)
        root_dt = parse_utc_timestamp(root_item.get("published_at") or root_item.get("discovered_at"))
        if root_dt is not None:
            root_age_hours = max(0.0, (now - root_dt).total_seconds() / 3600.0)
            if root_age_hours > config.EVENT_THREAD_WINDOW_HOURS:
                if has_delta:
                    return DedupResult(
                        is_duplicate=False,
                        matched_id=None,
                        reason=(
                            f"Event window expired ({root_age_hours:.1f}h > {config.EVENT_THREAD_WINDOW_HOURS}h) "
                            f"with new material facts ({delta_reason}); publishing as standalone story"
                        ),
                        stage="thread_window_expired",
                        matched_title=root_title,
                        classification=OUTCOME_NEW_STORY,
                        thread_root_message_id=None,
                        delta_reason=delta_reason,
                    )
                if "Local cross-source match (" in (match_reason or ""):
                    m_score = re.search(r"score=([0-9.]+)", match_reason)
                    m_jacc = re.search(r"jaccard=([0-9.]+)", match_reason)
                    m_anchors = re.search(r"anchors=([^;)\s]+)", match_reason)
                    parsed_score = float(m_score.group(1)) if m_score else 0.0
                    parsed_jacc = float(m_jacc.group(1)) if m_jacc else 0.0
                    raw_anchors = m_anchors.group(1) if m_anchors else ""
                    anchor_list = [
                        a.strip() for a in raw_anchors.split(",")
                        if a.strip() and a.strip() != "tokens"
                    ]
                    if not (parsed_jacc >= 0.25 or (parsed_score >= 0.75 and len(anchor_list) >= 2)):
                        return DedupResult(
                            is_duplicate=False,
                            matched_id=None,
                            reason=(
                                f"Weak stale local cross-source match ignored outside "
                                f"{config.EVENT_THREAD_WINDOW_HOURS}h window ({match_reason})"
                            ),
                            stage="stale_weak_local_match",
                            matched_title=root_title,
                            classification=OUTCOME_NEW_STORY,
                            thread_root_message_id=None,
                        )
                return DedupResult(
                    is_duplicate=True,
                    matched_id=matched_id,
                    reason=f"Stale repeat outside {config.EVENT_THREAD_WINDOW_HOURS}h thread window ({match_reason})",
                    stage=match_stage,
                    matched_title=matched_title,
                    classification=OUTCOME_DUPLICATE,
                )

        # Check 2: Active Telegram root message_id must exist to reply to
        if root_msg_id is None:
            cand_raw = f"{article.original_title or ''} {article.original_summary or ''}"
            if (
                allow_pending_cooldown
                and matched_item.get("is_published") is False
                and has_delta
                and bool(_ACUTE_EMERGENCY_HINTS_RE.search(cand_raw))
            ):
                return DedupResult(
                    is_duplicate=False,
                    matched_id=None,
                    reason="Deferring same-cycle acute update pending earlier sibling Telegram message_id",
                    stage="pending_cycle_root",
                    classification=OUTCOME_NEW_STORY,
                )
            return DedupResult(
                is_duplicate=True,
                matched_id=matched_id,
                reason=f"No telegram_message_id anchor on root event ({match_reason})",
                stage=match_stage,
                matched_title=matched_title,
                classification=OUTCOME_DUPLICATE,
            )

        # Check 3: Require genuinely new material development (anti-rephrase guard)
        if not has_delta:
            return DedupResult(
                is_duplicate=True,
                matched_id=matched_id,
                reason=f"No material delta over root story ({match_reason})",
                stage=match_stage,
                matched_title=matched_title,
                classification=OUTCOME_DUPLICATE,
            )

        # Check 4: Thread reply cap (< MAX_UPDATES_PER_THREAD = 3)
        if len(updates_in_thread) >= config.MAX_UPDATES_PER_THREAD:
            return DedupResult(
                is_duplicate=True,
                matched_id=matched_id,
                reason=(
                    f"Thread update cap reached ({len(updates_in_thread)}/{config.MAX_UPDATES_PER_THREAD} "
                    f"updates on root msg_id={root_msg_id})"
                ),
                stage="thread_cap_reached",
                matched_title=root_title,
                classification=OUTCOME_DUPLICATE,
            )

        # Check 5: Cooldown >= THREAD_UPDATE_COOLDOWN_MINUTES (20m), bypassed ONLY when strict breaking
        strict_breaking = is_strict_breaking(article)
        last_dt = root_dt
        for item in thread_items:
            dt = parse_utc_timestamp(item.get("published_at") or item.get("discovered_at"))
            if dt is not None and (last_dt is None or dt > last_dt):
                last_dt = dt

        if last_dt is not None and not strict_breaking:
            elapsed_minutes = max(0.0, (now - last_dt).total_seconds() / 60.0)
            if elapsed_minutes < config.THREAD_UPDATE_COOLDOWN_MINUTES:
                cand_raw = f"{article.original_title or ''} {article.original_summary or ''}"
                is_unscored_acute = (
                    allow_pending_cooldown
                    and float(getattr(article, "importance_score", 0.0) or 0.0) <= 0.0
                    and bool(_ACUTE_EMERGENCY_HINTS_RE.search(cand_raw))
                )
                if not is_unscored_acute:
                    return DedupResult(
                        is_duplicate=True,
                        matched_id=matched_id,
                        reason=(
                            f"Thread update cooldown active ({elapsed_minutes:.1f}m < "
                            f"{config.THREAD_UPDATE_COOLDOWN_MINUTES}m on root msg_id={root_msg_id})"
                        ),
                        stage="thread_cooldown",
                        matched_title=root_title,
                        classification=OUTCOME_DUPLICATE,
                        delta_reason=delta_reason,
                    )

        return DedupResult(
            is_duplicate=False,
            matched_id=int(root_item["id"]) if root_item.get("id") is not None else matched_id,
            reason=(
                f"Material update eligible for Live Thread reply to msg_id={root_msg_id} "
                f"({len(updates_in_thread)}/{config.MAX_UPDATES_PER_THREAD} used; {delta_reason})"
            ),
            stage=match_stage,
            matched_title=root_title,
            classification=OUTCOME_THREAD_UPDATE,
            thread_root_message_id=root_msg_id,
            delta_reason=delta_reason,
        )

    async def check_duplicate(
        self,
        article: Article,
        extra_recent: Optional[list[dict[str, Any]]] = None,
        recent_history: Optional[list[dict[str, Any]]] = None,
        *,
        allow_pending_cooldown: bool = False,
    ) -> DedupResult:
        """
        Classify `article` into NEW_STORY | THREAD_UPDATE | DUPLICATE against
        the last `DEDUP_HISTORY_HOURS` (48-72h) or same-cycle accepted items using 0 Gemini calls.
        """
        db_history = await self._load_history(recent_history)
        combined_history = list(extra_recent or []) + db_history
        if not combined_history:
            return DedupResult(
                is_duplicate=False,
                reason="No recent published headlines in lookback window",
                stage="none",
                classification=OUTCOME_NEW_STORY,
            )

        # Stage 0: Canonical English event_key & event_entities match (if populated)
        ev_match = self._event_key_and_entities_match_item(article, combined_history)
        if ev_match is not None:
            matched_item, stage, reason = ev_match
            return self._classify_matched_event(
                article, matched_item, combined_history, stage, reason,
                allow_pending_cooldown=allow_pending_cooldown,
            )

        # Stage A: Fast normalized headline similarity
        fast_hit = self._fast_similarity_check(article, combined_history)
        if fast_hit is not None:
            matched_item, _, reason = fast_hit
            return self._classify_matched_event(
                article, matched_item, combined_history, "fast", reason,
                allow_pending_cooldown=allow_pending_cooldown,
            )

        # Stage B: Zero-API local semantic / entity / concept match
        sem_hit = self._local_semantic_match_item(article, combined_history)
        if sem_hit is not None:
            matched_item, _, reason = sem_hit
            return self._classify_matched_event(
                article, matched_item, combined_history, "local_semantic", reason,
                allow_pending_cooldown=allow_pending_cooldown,
            )

        return DedupResult(
            is_duplicate=False,
            matched_id=None,
            reason="Distinct event (local zero-API dedup)",
            stage="local_semantic",
            classification=OUTCOME_NEW_STORY,
        )

    async def check_event_match(
        self,
        article: Article,
        extra_recent: Optional[list[dict[str, Any]]] = None,
        recent_history: Optional[list[dict[str, Any]]] = None,
    ) -> DedupResult:
        """
        Post-Gemini-scoring / pre-translation cross-language check on `event_key`,
        `event_entities`, and strict breaking/cooldown rules.
        """
        db_history = await self._load_history(recent_history)
        combined_history = list(extra_recent or []) + db_history
        if not combined_history:
            return DedupResult(is_duplicate=False, stage="event_key", classification=OUTCOME_NEW_STORY)

        # Re-check structured event match OR re-verify pending thread cooldown once score/is_breaking is known
        ev_match = self._event_key_and_entities_match_item(article, combined_history)
        if ev_match is not None:
            matched_item, stage, reason = ev_match
            return self._classify_matched_event(
                article, matched_item, combined_history, stage, reason,
                allow_pending_cooldown=False,
            )

        if getattr(article, "thread_root_message_id", None) is not None or getattr(article, "is_thread_update", False):
            # Re-verify strict cooldown now that real score & is_breaking are set
            fast_hit = self._fast_similarity_check(article, combined_history)
            sem_hit = fast_hit or self._local_semantic_match_item(article, combined_history)
            if sem_hit is not None:
                matched_item, _, reason = sem_hit
                return self._classify_matched_event(
                    article, matched_item, combined_history, "post_scoring_thread", reason,
                    allow_pending_cooldown=False,
                )

        return DedupResult(is_duplicate=False, stage="event_key", classification=OUTCOME_NEW_STORY)

    async def check_post_translation_duplicate(
        self,
        article: Article,
        extra_recent: Optional[list[dict[str, Any]]] = None,
        recent_history: Optional[list[dict[str, Any]]] = None,
    ) -> DedupResult:
        """
        Final Post-Translation Sorani Kurdish Safety Gate right before card generation & publish:
          - If already classified THREAD_UPDATE: verifies the translated Kurdish text genuinely
            adds new facts vs prior Sorani text in that thread (downgrades to DUPLICATE if repeated).
          - If NEW_STORY: compares translated Kurdish title/summary against 48-72h history &
            current cycle to classify NEW_STORY | THREAD_UPDATE | DUPLICATE cleanly.
        """
        db_history = await self._load_history(recent_history)
        combined_history = list(extra_recent or []) + db_history
        if not combined_history:
            return DedupResult(
                is_duplicate=False,
                stage="post_translation_sorani",
                classification=(
                    OUTCOME_THREAD_UPDATE
                    if getattr(article, "thread_root_message_id", None) is not None
                    else OUTCOME_NEW_STORY
                ),
                thread_root_message_id=getattr(article, "thread_root_message_id", None),
            )

        existing_root_msg = getattr(article, "thread_root_message_id", None)
        is_existing_thread_candidate = bool(
            getattr(article, "is_thread_update", False) or existing_root_msg is not None
        )

        # 1. If already earmarked as THREAD_UPDATE, validate Sorani text vs that thread specifically!
        if is_existing_thread_candidate and existing_root_msg is not None:
            thread_posts = [
                it for it in combined_history
                if (article.id is None or it.get("id") != article.id)
                and (
                    (it.get("telegram_message_id") == existing_root_msg and it.get("thread_root_message_id") is None)
                    or it.get("thread_root_message_id") == existing_root_msg
                )
            ]
            if thread_posts:
                root_ref = next(
                    (
                        p for p in thread_posts
                        if p.get("telegram_message_id") == existing_root_msg
                        and p.get("thread_root_message_id") is None
                    ),
                    thread_posts[0],
                )
                thread_guard_ok, thread_guard_reason = check_threading_country_and_entity_guard(article, root_ref)
                if not thread_guard_ok:
                    logger.info(
                        "[THREAD GUARD] Clearing invalid pre-earmarked thread root msg_id=%s (%s)",
                        existing_root_msg,
                        thread_guard_reason,
                    )
                    thread_posts = []
            if thread_posts:
                cand_clean_t = strip_breaking_prefix_for_dedup(article.translated_title or "")
                cand_clean_s = strip_breaking_prefix_for_dedup((article.translated_summary or "")[:320])
                cand_ku_title = normalize_arabic_kurdish_text(cand_clean_t)
                cand_ku_sum = normalize_arabic_kurdish_text(cand_clean_s)
                cand_nums = _extract_numbers(f"{cand_clean_t} {cand_clean_s}")
                cand_markers, _ = _extract_material_markers(f"{cand_ku_title} {cand_ku_sum}")
                cand_tokens = _tokenize_sorani(f"{cand_clean_t} {cand_clean_s}")

                prior_sorani_text = " ".join(
                    f"{strip_breaking_prefix_for_dedup(p.get('translated_title') or '')} "
                    f"{strip_breaking_prefix_for_dedup(p.get('translated_summary') or '')}"
                    for p in thread_posts
                )
                prior_nums = _extract_numbers(prior_sorani_text)
                prior_markers, _ = _extract_material_markers(normalize_arabic_kurdish_text(prior_sorani_text))
                has_sorani_delta = bool((cand_nums - prior_nums) or (cand_markers - prior_markers))

                for p in thread_posts:
                    p_clean_t = strip_breaking_prefix_for_dedup(p.get("translated_title") or "")
                    p_clean_s = strip_breaking_prefix_for_dedup((p.get("translated_summary") or "")[:320])
                    p_title = normalize_arabic_kurdish_text(p_clean_t)
                    p_sum = normalize_arabic_kurdish_text(p_clean_s)
                    if not p_title and not p_sum:
                        continue
                    p_tokens = _tokenize_sorani(f"{p_clean_t} {p_clean_s}")
                    shared = cand_tokens & p_tokens
                    contain = len(shared) / max(1, min(len(cand_tokens), len(p_tokens))) if (cand_tokens and p_tokens) else 0.0
                    t_fuzz = fuzz.ratio(cand_ku_title, p_title) / 100.0 if (cand_ku_title and p_title) else 0.0
                    s_fuzz = fuzz.token_set_ratio(cand_ku_sum, p_sum) / 100.0 if (cand_ku_sum and p_sum) else 0.0

                    if (t_fuzz >= 0.72 or (s_fuzz >= 0.78 and contain >= 0.65)) and not has_sorani_delta:
                        matched_title = _reference_display_title(p)
                        return DedupResult(
                            is_duplicate=True,
                            matched_id=int(p["id"]) if p.get("id") is not None else None,
                            reason=(
                                f"Post-translation Sorani check downgraded THREAD_UPDATE to DUPLICATE: "
                                f"Kurdish text repeats '{matched_title[:80]}'"
                            ),
                            stage="post_translation_sorani",
                            matched_title=matched_title,
                            classification=OUTCOME_DUPLICATE,
                            thread_root_message_id=None,
                        )

                # Re-run strict thread check with Sorani text included
                rep = thread_posts[0]
                return self._classify_matched_event(
                    article,
                    rep,
                    combined_history,
                    "post_translation_thread",
                    f"Verified Sorani thread update on msg_id={existing_root_msg}",
                    allow_pending_cooldown=False,
                )

        # 2. Check structured event_key / event_entities first (including translator metadata)
        ev_match = self._event_key_and_entities_match_item(article, combined_history)
        if ev_match is not None:
            matched_item, stage, reason = ev_match
            return self._classify_matched_event(
                article, matched_item, combined_history, stage, reason,
                allow_pending_cooldown=False,
            )

        # 3. Compare breaking-prefix-stripped & stopword-stripped Kurdish title & summary
        cand_clean_title = strip_breaking_prefix_for_dedup(article.translated_title or "")
        cand_clean_sum = strip_breaking_prefix_for_dedup((article.translated_summary or "")[:320])
        cand_ku_title = normalize_arabic_kurdish_text(cand_clean_title)
        cand_ku_sum = normalize_arabic_kurdish_text(cand_clean_sum)
        if not cand_ku_title and not cand_ku_sum:
            return DedupResult(is_duplicate=False, stage="post_translation_sorani", classification=OUTCOME_NEW_STORY)

        cand_title_tokens = _tokenize_sorani(cand_clean_title)
        cand_all_tokens = _tokenize_sorani(f"{cand_clean_title} {cand_clean_sum}")
        cand_title_clean_str = " ".join(sorted(cand_title_tokens))
        cand_4grams = _char_ngrams(" ".join(cand_title_tokens), n=4)
        cand_places, cand_actions, cand_entities = _extract_event_concepts(
            f"{cand_clean_title} {cand_clean_sum}"
        )

        now_utc = datetime.now(timezone.utc)
        best_score = 0.0
        best_item: Optional[dict[str, Any]] = None
        best_detail = ""

        for item in combined_history:
            if article.id is not None and item.get("id") == article.id:
                continue
            guard_ok, _ = check_threading_country_and_entity_guard(article, item)
            if not guard_ok:
                continue

            ref_raw_title = strip_breaking_prefix_for_dedup((item.get("translated_title") or "").strip())
            ref_raw_sum = strip_breaking_prefix_for_dedup((item.get("translated_summary") or "").strip()[:320])
            if not ref_raw_title and not ref_raw_sum:
                continue

            ref_ku_title = normalize_arabic_kurdish_text(ref_raw_title)
            ref_title_tokens = _tokenize_sorani(ref_raw_title)
            ref_all_tokens = _tokenize_sorani(f"{ref_raw_title} {ref_raw_sum}")
            if not cand_all_tokens or not ref_all_tokens:
                continue

            shared_all = cand_all_tokens & ref_all_tokens
            shared_title = cand_title_tokens & ref_title_tokens
            shared_specific = {tok for tok in shared_all if not _is_generic_conflict_token(tok)}

            tok_jaccard = len(shared_all) / max(1, len(cand_all_tokens | ref_all_tokens))
            tok_contain = len(shared_all) / max(1, min(len(cand_all_tokens), len(ref_all_tokens)))

            ref_title_clean_str = " ".join(sorted(ref_title_tokens))
            if cand_ku_title and ref_ku_title and cand_title_clean_str and ref_title_clean_str:
                base_fuzz = max(
                    fuzz.ratio(cand_ku_title, ref_ku_title),
                    fuzz.token_sort_ratio(cand_title_clean_str, ref_title_clean_str),
                )
                # Guard token_set_ratio against 1-2 word stub headlines producing 1.00 on 1 shared word
                if min(len(cand_title_tokens), len(ref_title_tokens)) >= 3 and len(shared_title) >= 2:
                    base_fuzz = max(
                        base_fuzz,
                        fuzz.token_set_ratio(cand_title_clean_str, ref_title_clean_str),
                    )
                title_fuzz = base_fuzz / 100.0
            else:
                title_fuzz = 0.0

            ref_4grams = _char_ngrams(" ".join(ref_title_tokens), n=4)
            gram_jaccard = (
                len(cand_4grams & ref_4grams) / max(1, len(cand_4grams | ref_4grams))
                if (cand_4grams and ref_4grams)
                else 0.0
            )
            gram_contain = (
                len(cand_4grams & ref_4grams) / max(1, min(len(cand_4grams), len(ref_4grams)))
                if (cand_4grams and ref_4grams)
                else 0.0
            )

            ref_places, ref_actions, ref_entities = _extract_event_concepts(f"{ref_raw_title} {ref_raw_sum}")
            shared_concept_actions = cand_actions & ref_actions
            shared_concept_places = (cand_places & ref_places) | (cand_entities & ref_entities)

            min_signals = int(getattr(config, "DEDUP_MIN_SPECIFIC_SIGNALS", 2))
            high_sim = float(getattr(config, "DEDUP_HIGH_TEXT_SIMILARITY_THRESHOLD", 0.80))
            distinct_sorani_signals = (
                len(shared_specific)
                + len(shared_concept_places - _BROAD_LOCATION_CONCEPTS)
                + len(shared_concept_actions - _BROAD_ACTION_CONCEPTS)
            )
            direct_title_dup = bool(
                len(shared_specific) >= 1
                and (
                    (title_fuzz >= high_sim and (tok_jaccard >= 0.18 or tok_contain >= 0.45))
                    or (
                        title_fuzz >= 0.72
                        and distinct_sorani_signals >= min_signals
                        and (tok_jaccard >= 0.18 or tok_contain >= 0.45)
                    )
                )
            )
            rephrased_sorani_dup = bool(
                len(shared_specific) >= 2
                and (
                    tok_jaccard >= 0.40
                    or tok_contain >= 0.55
                    or title_fuzz >= 0.62
                    or (gram_jaccard >= 0.36 and len(shared_title) >= 2)
                )
            )
            concept_sorani_dup = bool(
                shared_concept_actions
                and shared_concept_places
                and (gram_contain >= 0.45 or tok_contain >= 0.38 or len(shared_specific) >= 1)
            )

            if direct_title_dup or rephrased_sorani_dup or concept_sorani_dup:
                combined = max(
                    title_fuzz,
                    (0.45 * tok_contain) + (0.30 * gram_jaccard) + (0.25 * title_fuzz),
                )
                # Never block when both lexical Jaccard overlap and combined score are low.
                if tok_jaccard < 0.18 and combined < 0.55:
                    continue
                # For matches > 24h old, require higher overlap so a brand-new story is
                # never blocked by yesterday's loosely related report.
                ref_dt = parse_utc_timestamp(item.get("published_at") or item.get("discovered_at"))
                if ref_dt is not None:
                    ref_age_hours = max(0.0, (now_utc - ref_dt).total_seconds() / 3600.0)
                    if ref_age_hours > 24.0 and (tok_jaccard < 0.25 or combined < 0.65):
                        continue
                if combined > best_score:
                    best_score = combined
                    best_item = item
                    best_detail = (
                        f"Sorani dedup score={combined:.2f}, jaccard={tok_jaccard:.2f}, "
                        f"fuzz={title_fuzz:.2f}, specific={','.join(sorted(shared_specific)[:4]) or 'concepts'}"
                    )

        if best_item is not None:
            matched_title = _reference_display_title(best_item)
            if str(best_item.get("source_name") or "").strip().lower() == "admin manual":
                return DedupResult(
                    is_duplicate=True,
                    matched_id=int(best_item["id"]) if best_item.get("id") is not None else None,
                    reason=(
                        f"Duplicate story blocked: already manually published by admin "
                        f"('{matched_title[:80]}'; {best_detail})"
                    ),
                    stage="post_translation_admin_dedup",
                    matched_title=matched_title,
                    classification=OUTCOME_DUPLICATE,
                )
            return self._classify_matched_event(
                article,
                best_item,
                combined_history,
                "post_translation_sorani",
                f"Duplicate story blocked: matched '{matched_title[:100]}' ({best_detail})",
                allow_pending_cooldown=False,
            )

        return DedupResult(
            is_duplicate=False,
            reason="Distinct Sorani story",
            stage="country_entity_guard" if (is_existing_thread_candidate and existing_root_msg is not None) else "post_translation_sorani",
            classification=OUTCOME_NEW_STORY,
            thread_root_message_id=None,
        )
