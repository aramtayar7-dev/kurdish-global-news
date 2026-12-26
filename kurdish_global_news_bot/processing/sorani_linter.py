"""
Kurdish Global News Bot — Deterministic Sorani Editorial Linter & Number Guard

Fast, zero-API post-translation quality pass executed immediately before publishing:
  1. Stray Arabic character normalization (`ي`/`ى` -> `ی`, `ك` -> `ک`, `ة` -> `ە`,
     and trailing `ه` on common Sorani nouns/countries -> `ە`) while protecting URLs.
  2. Deterministic repair of known literal AI/MT slips in Central Kurdish (Sorani):
     - `سەرۆکشارە` -> `پایتەخت` (and inflected forms like `سەرۆکشاری` -> `پایتەختی`)
     - `کوشتار لێکەوتەوە` -> `کوژراوی لێکەوتەوە`
  3. Number Guard:
     - Extracts key numeric facts (casualties, percentages, currency/counts) from
       both source text (EN/AR/Sorani) and translated Sorani text.
     - Logs a structured `[NUMBER GUARD]` warning when major numeric discrepancies occur.
     - Restores exact source figures where a 1-to-1 unambiguous mismatch occurs in a
       matching semantic slot (e.g., percentage, currency amount, or single casualty count).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
from typing import Optional

logger = logging.getLogger("processing.sorani_linter")

_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_TO_ASCII_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_TO_KURDISH_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

_BOUNDARY_LEFT = r"(?<![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9\u200C])"
_BOUNDARY_RIGHT = r"(?![A-Za-z0-9_\u0621-\u064A\u0660-\u0669\u0671-\u06D5\u06F0-\u06F9\u200C])"

# Common Sorani nouns / countries / adjectives that frequently leak Arabic trailing `ه` (U+0647)
# instead of Sorani `ە` (U+06D5).
_TRAILING_HA_SORANI_WORDS: tuple[str, ...] = (
    "ئۆکرانیه",
    "ڕووسیه",
    "رووسیه",
    "سووریه",
    "سوریه",
    "تورکیه",
    "بەصره",
    "بەسره",
    "غەززه",
    "بەلجیکه",
    "ئیتالیا",
    "ئەڵمانیه",
    "فەڕەنسه",
    "فەرەنسه",
    "ئێستایه",
    "دەوڵەته",
    "حکومەته",
    "حکوومەته",
    "وەزارەته",
    "پێشمەرگه",
    "سەرکردایەتییه",
    "تەقینەوه",
    "کۆبوونەوه",
    "بەیاننامه",
    "سەرچاوه",
    "ناوچه",
    "ئاگادارکردنەوه",
    "ئەمنییه",
    "سەربازییه",
    "سیاسییه",
    "فەرمییه",
    "نێودەوڵەتییه",
    "گرنگه",
    "نوێیه",
    "هەیه",
    "نییه",
    "دەکاته",
    "دەبێته",
    "دەدرێته",
    "دەکرێته",
    "خستنه",
    "کرانه",
    "خرانه",
    "بۆته",
    "بووه",
    "کردووه",
    "داوه",
    "هاتووه",
    "چووه",
    "ماوه",
    "بووەتەوه",
    "کردەوه",
    "ڕاگەیاندەوه",
    "وەڵامدانەوه",
    "بەپەله",
    "ڕێککەوتنه",
    "دانوستانه",
    "پڕۆژه",
    "بودجه",
    "مووچه",
    "بنکه",
    "پێگه",
    "فڕۆکه",
    "بۆمبەوه",
    "گەوره",
    "ئۆپەراسیۆنه",
    "هەرێمه",
    "پارێزگه",
    "ئەمجاره",
    "لێدوانه",
    "ئەگەرچه",
    "لەسەره",
    "سەرەکه",
)

# Known literal AI / machine-translation slips -> natural journalistic Sorani
_LITERAL_AI_SLIPS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    # Known bilingual Persian/Arabic + Sorani glosses (`مسیر یان ڕێڕەوی` -> `ڕێڕەوی`) & raw `مسیر`
    (
        "bilingual_masir_yan_reraw",
        re.compile(rf"{_BOUNDARY_LEFT}مس[یي]ر[یي]?\s+یان\s+(ڕێڕەو[\u0621-\u064A\u0671-\u06D5]*){_BOUNDARY_RIGHT}"),
        r"\1",
    ),
    (
        "bilingual_reraw_yan_masir",
        re.compile(rf"{_BOUNDARY_LEFT}(ڕێڕەو[\u0621-\u064A\u0671-\u06D5]*)\s+یان\s+مس[یي]ر[\u0621-\u064A\u0671-\u06D5]*{_BOUNDARY_RIGHT}"),
        r"\1",
    ),
    (
        "persian_masiri_to_rerawi",
        re.compile(rf"{_BOUNDARY_LEFT}مس[یي]ر([یێ]|ەکان|ەکانی|ێک|ێکی|دا|ەوە){_BOUNDARY_RIGHT}"),
        r"ڕێڕەو\1",
    ),
    (
        "persian_masir_to_reraw",
        re.compile(rf"{_BOUNDARY_LEFT}مس[یي]ر{_BOUNDARY_RIGHT}"),
        "ڕێڕەو",
    ),
    (
        "literal_breaking_shkandin_prefix",
        re.compile(r"^\s*شکاندن\s*(?:\||:|[-–—•»/])+\s*"),
        "",
    ),
    (
        "saroksharay_to_paytexti",
        re.compile(rf"{_BOUNDARY_LEFT}سەرۆکشارەی{_BOUNDARY_RIGHT}"),
        "پایتەختی",
    ),
    (
        "sarokshara_to_paytext",
        re.compile(rf"{_BOUNDARY_LEFT}سەرۆکشارە{_BOUNDARY_RIGHT}"),
        "پایتەخت",
    ),
    (
        "sarokshari_to_paytexti",
        re.compile(rf"{_BOUNDARY_LEFT}سەرۆکشاری{_BOUNDARY_RIGHT}"),
        "پایتەختی",
    ),
    (
        "sarokshar_to_paytext",
        re.compile(rf"{_BOUNDARY_LEFT}سەرۆکشار{_BOUNDARY_RIGHT}"),
        "پایتەخت",
    ),
    (
        "kushtar_lekawtawa_to_kuzhrawi",
        re.compile(rf"{_BOUNDARY_LEFT}کوشتار\s+لێکەوتەوە{_BOUNDARY_RIGHT}"),
        "کوژراوی لێکەوتەوە",
    ),
    (
        "kushtari_lekawtawa_to_kuzhrawi",
        re.compile(rf"{_BOUNDARY_LEFT}کوشتاری\s+لێکەوتەوە{_BOUNDARY_RIGHT}"),
        "کوژراوی لێکەوتەوە",
    ),
    (
        "hallucinated_kanari_bawki_suffix_awa",
        re.compile(rf"{_BOUNDARY_LEFT}کەنار(?:ی|ى|ەی|ەى)\s+باوک[یى]ی?ەوە{_BOUNDARY_RIGHT}"),
        "کەناری ڕۆژئاواوە",
    ),
    (
        "hallucinated_kanari_bawki_to_west_bank",
        re.compile(rf"{_BOUNDARY_LEFT}کەنار(?:ی|ى|ەی|ەى)\s+باوک[یى](?P<suffix>دا|ش|){_BOUNDARY_RIGHT}"),
        r"کەناری ڕۆژئاوا\g<suffix>",
    ),
    (
        "arabic_al_daffa_al_gharbiya_to_west_bank",
        re.compile(rf"{_BOUNDARY_LEFT}الضف[ةهە]\s+الغرب[يی][ةهە]{_BOUNDARY_RIGHT}"),
        "کەناری ڕۆژئاوا",
    ),
    (
        "arabic_proclitic_bi_al_daffa_to_west_bank",
        re.compile(rf"{_BOUNDARY_LEFT}بالضف[ةهە](?:\s+الغرب[يی][ةهە])?(?!\s+(?:الشرق[يی][ةهە]|الأخرى|الاخرى|الجنوب[يی][ةهە]|الشمال[يی][ةهە]|اليسرى|اليمنى|نهر)){_BOUNDARY_RIGHT}"),
        "لە کەناری ڕۆژئاوا",
    ),
    (
        "arabic_proclitic_li_al_daffa_to_west_bank",
        re.compile(rf"{_BOUNDARY_LEFT}للضف[ةهە](?:\s+الغرب[يی][ةهە])?(?!\s+(?:الشرق[يی][ةهە]|الأخرى|الاخرى|الجنوب[يی][ةهە]|الشمال[يی][ةهە]|اليسرى|اليمنى|نهر)){_BOUNDARY_RIGHT}"),
        "بۆ کەناری ڕۆژئاوا",
    ),
    (
        "arabic_proclitic_wa_al_daffa_to_west_bank",
        re.compile(rf"{_BOUNDARY_LEFT}والضف[ةهە](?:\s+الغرب[يی][ةهە])?(?!\s+(?:الشرق[يی][ةهە]|الأخرى|الاخرى|الجنوب[يی][ةهە]|الشمال[يی][ةهە]|اليسرى|اليمنى|نهر)){_BOUNDARY_RIGHT}"),
        "و کەناری ڕۆژئاوا",
    ),
    (
        "arabic_al_daffa_to_west_bank",
        re.compile(rf"{_BOUNDARY_LEFT}الضف[ةهە](?!\s+(?:الشرق[يی][ةهە]|الأخرى|الاخرى|الجنوب[يی][ةهە]|الشمال[يی][ةهە]|اليسرى|اليمنى|نهر)){_BOUNDARY_RIGHT}"),
        "کەناری ڕۆژئاوا",
    ),
    (
        "english_west_bank_to_kanari_rozhawa",
        re.compile(r"(?<![A-Za-z0-9_])West\s+Bank(?![A-Za-z0-9_])", re.IGNORECASE),
        "کەناری ڕۆژئاوا",
    ),
    (
        "kushtar_lebakawet_to_kuzhraw",
        re.compile(rf"{_BOUNDARY_LEFT}کوشتاری\s+لێکەوتووەتەوە{_BOUNDARY_RIGHT}"),
        "کوژراوی لێکەوتووەتەوە",
    ),
    # Pure Sorani broadcast-journalism vocabulary polish (raw Arabic/Persian loanwords -> Sorani)
    (
        "loanword_tasisat_plural_suffix_to_damezrawa",
        re.compile(
            rf"{_BOUNDARY_LEFT}ت[اأئ]س[یي]سات[ەه](?P<suf>کان(?:[یي]|مان|تان|یان|دا|ەوە|یش|ش)?|کە(?:[یي]|ش|دا)?){_BOUNDARY_RIGHT}"
        ),
        r"دامەزراوە\g<suf>",
    ),
    (
        "loanword_tasisata_to_damezrawa",
        re.compile(rf"{_BOUNDARY_LEFT}ت[اأئ]س[یي]سات[ەه]{_BOUNDARY_RIGHT}"),
        "دامەزراوە",
    ),
    (
        "loanword_tasisati_to_damezraway",
        re.compile(rf"{_BOUNDARY_LEFT}ت[اأئ]س[یي]سات[یي](?P<suf>دا|ش|){_BOUNDARY_RIGHT}"),
        r"دامەزراوەی\g<suf>",
    ),
    (
        "loanword_tasisat_to_damezrawa",
        re.compile(rf"{_BOUNDARY_LEFT}ت[اأئ]س[یي]سات(?P<suf>دا|ش|){_BOUNDARY_RIGHT}"),
        r"دامەزراوە\g<suf>",
    ),
    (
        "loanword_muassasat_plural_suffix_to_damudezga",
        re.compile(
            rf"{_BOUNDARY_LEFT}(?:م[ؤو]سس?ات|موئەسس?ەسات)[ەه]?(?P<suf>کان(?:[یي]|مان|تان|یان|دا|ش)?){_BOUNDARY_RIGHT}"
        ),
        r"دامودەزگا\g<suf>",
    ),
    (
        "loanword_muassasati_to_damudezgakani",
        re.compile(rf"{_BOUNDARY_LEFT}(?:م[ؤو]سس?ات|موئەسس?ەسات)[یي]{_BOUNDARY_RIGHT}"),
        "دامودەزگاکانی",
    ),
    (
        "loanword_muassasat_to_damudezga",
        re.compile(rf"{_BOUNDARY_LEFT}(?:م[ؤو]سس?ات|موئەسس?ەسات)[ەه]?(?P<suf>دا|ش|){_BOUNDARY_RIGHT}"),
        r"دامودەزگا\g<suf>",
    ),
    (
        "loanword_muassasa_izafe_to_damudezgay",
        re.compile(rf"{_BOUNDARY_LEFT}(?:م[ؤو]سس?|موئەسس?ەس)[ەةه][یي]{_BOUNDARY_RIGHT}"),
        "دامودەزگای",
    ),
    (
        "loanword_muassasa_to_damudezga",
        re.compile(rf"{_BOUNDARY_LEFT}(?:م[ؤو]سس?|موئەسس?ەس)[ەةه]{_BOUNDARY_RIGHT}"),
        "دامودەزگا",
    ),
    (
        "loanword_vezaret_kharejeh_to_wezareti_darawa",
        re.compile(rf"{_BOUNDARY_LEFT}وزارت\s+(?:امور\s+)?خارج[هە]{_BOUNDARY_RIGHT}"),
        "وەزارەتی دەرەوە",
    ),
    (
        "loanword_wizarat_kharijiya_to_wezareti_darawa",
        re.compile(rf"{_BOUNDARY_LEFT}وزار[ةهە]\s+الخارج[یي][ةهە]{_BOUNDARY_RIGHT}"),
        "وەزارەتی دەرەوە",
    ),
    (
        "loanword_vezaret_defa_to_wezareti_bargri",
        re.compile(rf"{_BOUNDARY_LEFT}وزارت\s+دفاع{_BOUNDARY_RIGHT}"),
        "وەزارەتی بەرگری",
    ),
    (
        "loanword_wizarat_difa_to_wezareti_bargri",
        re.compile(rf"{_BOUNDARY_LEFT}وزار[ةهە]\s+الدفاع{_BOUNDARY_RIGHT}"),
        "وەزارەتی بەرگری",
    ),
    (
        "loanword_wizaret_to_wezaret",
        re.compile(rf"{_BOUNDARY_LEFT}وزارەت(?P<suf>[یي]|ەکە[یي]?|ەکان[یي]?|دا|ش|){_BOUNDARY_RIGHT}"),
        r"وەزارەت\g<suf>",
    ),
    (
        "loanword_wizara_to_wezareti",
        re.compile(rf"{_BOUNDARY_LEFT}وزار[ةهە]{_BOUNDARY_RIGHT}"),
        "وەزارەتی",
    ),
    (
        "loanword_tasrihat_plural_to_ledwanakan",
        re.compile(
            rf"{_BOUNDARY_LEFT}(?:تصریحات|تصريحات|تەسریحات)ەکان(?P<suf>[یي]|مان|تان|یان|دا|ش|){_BOUNDARY_RIGHT}"
        ),
        r"لێدوانەکان\g<suf>",
    ),
    (
        "loanword_tasrihati_to_ledwanakani",
        re.compile(rf"{_BOUNDARY_LEFT}(?:تصریحات|تصريحات|تەسریحات)[یي]{_BOUNDARY_RIGHT}"),
        "لێدوانەکانی",
    ),
    (
        "loanword_tasrihat_to_ledwanakan",
        re.compile(rf"{_BOUNDARY_LEFT}(?:تصریحات|تصريحات|تەسریحات)(?P<suf>دا|ش|){_BOUNDARY_RIGHT}"),
        r"لێدوانەکان\g<suf>",
    ),
    (
        "loanword_ijtima_suffix_to_kobunawa",
        re.compile(
            rf"{_BOUNDARY_LEFT}(?:اجتماع|ئجتیماع|ئیجتیماع)ە(?P<suf>کان(?:[یي]|مان|تان|یان|دا|ش)?|کە(?:[یي]|ش|دا)?){_BOUNDARY_RIGHT}"
        ),
        r"کۆبوونەوە\g<suf>",
    ),
    (
        "loanword_ijtima_indef_to_kobunawayek",
        re.compile(rf"{_BOUNDARY_LEFT}(?:اجتماع|ئجتیماع|ئیجتیماع)ێک(?P<suf>[یي]|دا|ەوە|){_BOUNDARY_RIGHT}"),
        r"کۆبوونەوەیەک\g<suf>",
    ),
    (
        "loanword_ijtima_izafe_to_kobunaway",
        re.compile(rf"{_BOUNDARY_LEFT}(?:اجتماع|ئجتیماع|ئیجتیماع)[یي]{_BOUNDARY_RIGHT}"),
        "کۆبوونەوەی",
    ),
    (
        "loanword_ijtima_to_kobunawa",
        re.compile(rf"{_BOUNDARY_LEFT}(?:اجتماع|ئجتیماع|ئیجتیماع)(?P<suf>دا|ش|){_BOUNDARY_RIGHT}"),
        r"کۆبوونەوە\g<suf>",
    ),
    (
        "loanword_tahqiqat_plural_to_lekolinawakan",
        re.compile(
            rf"{_BOUNDARY_LEFT}تحق[یي]قاتەکان(?P<suf>[یي]|مان|تان|یان|دا|ش|){_BOUNDARY_RIGHT}"
        ),
        r"لێکۆڵینەوەکان\g<suf>",
    ),
    (
        "loanword_tahqiqati_to_lekolinawakani",
        re.compile(rf"{_BOUNDARY_LEFT}تحق[یي]قات[یي]{_BOUNDARY_RIGHT}"),
        "لێکۆڵینەوەکانی",
    ),
    (
        "loanword_tahqiqat_to_lekolinawakan",
        re.compile(rf"{_BOUNDARY_LEFT}تحق[یي]قات(?P<suf>دا|ش|){_BOUNDARY_RIGHT}"),
        r"لێکۆڵینەوەکان\g<suf>",
    ),
    (
        "loanword_amaliyat_to_operasyon",
        re.compile(rf"{_BOUNDARY_LEFT}عمل[یي]ات{_BOUNDARY_RIGHT}"),
        "ئۆپەراسیۆن",
    ),
    # Recurring raw Persian/Arabic military & political terms -> pure broadcast Sorani
    # Multi-word phrases MUST precede standalone words!
    (
        "loanword_niruy_quds_sepah_to_faylaq_quds_supay_pasdaran",
        re.compile(rf"{_BOUNDARY_LEFT}ن[یي]رو[یي]\s+قدس\s+سپاه(?:\s+پاسداران)?{_BOUNDARY_RIGHT}"),
        "فەیلەقی قودسی سوپای پاسداران",
    ),
    (
        "loanword_niruy_quds_to_faylaq_quds",
        re.compile(rf"{_BOUNDARY_LEFT}ن[یي]رو[یي]\s+قدس{_BOUNDARY_RIGHT}"),
        "فەیلەقی قودس",
    ),
    (
        "loanword_sepah_pasdaran_to_supay_pasdaran",
        re.compile(rf"{_BOUNDARY_LEFT}سپاه\s+پاسداران(?:\s+انقلاب\s+اسلام[یي])?{_BOUNDARY_RIGHT}"),
        "سوپای پاسداران",
    ),
    (
        "loanword_sepah_to_supay_pasdaran",
        re.compile(rf"{_BOUNDARY_LEFT}سپاه{_BOUNDARY_RIGHT}"),
        "سوپای پاسداران",
    ),
    (
        "loanword_lashkar_zainabiyoun_to_liway_zainabiyoun",
        re.compile(rf"{_BOUNDARY_LEFT}لشکر\s+ز[یي]نب[یي]ون{_BOUNDARY_RIGHT}"),
        "لیوای زەینەبییون",
    ),
    (
        "loanword_lashkar_to_liwa",
        re.compile(rf"{_BOUNDARY_LEFT}لشکر{_BOUNDARY_RIGHT}"),
        "لیوا",
    ),
    (
        "loanword_majlis_amn_international_to_anjumani_asayish_un",
        re.compile(rf"{_BOUNDARY_LEFT}مجلس\s+الأمن\s+الدول[یي]{_BOUNDARY_RIGHT}"),
        "ئەنجوومەنی ئاسایشی نەتەوە یەکگرتووەکان",
    ),
    (
        "loanword_majlis_amn_to_anjumani_asayish",
        re.compile(rf"{_BOUNDARY_LEFT}مجلس\s+(?:الأمن|الامن){_BOUNDARY_RIGHT}"),
        "ئەنجوومەنی ئاسایش",
    ),
    (
        "loanword_artesh_to_supa",
        re.compile(rf"{_BOUNDARY_LEFT}ارتش[یي]{_BOUNDARY_RIGHT}"),
        "سوپایی",
    ),
    (
        "loanword_artesh_standalone_to_supa",
        re.compile(rf"{_BOUNDARY_LEFT}ارتش{_BOUNDARY_RIGHT}"),
        "سوپا",
    ),
    (
        "loanword_pahpad_plural_to_dronekan",
        re.compile(rf"{_BOUNDARY_LEFT}پهپاد(?:[\u200c\s]?ها[یي])?{_BOUNDARY_RIGHT}"),
        lambda m: "درۆنەکانی" if "های" in m.group(0) or "ها" in m.group(0) else "درۆن",
    ),
    (
        "loanword_pahpad_adj_to_droni",
        re.compile(rf"{_BOUNDARY_LEFT}پهپاد[یي]{_BOUNDARY_RIGHT}"),
        "درۆنی",
    ),
    (
        "loanword_mushak_plural_to_mushakekan",
        re.compile(rf"{_BOUNDARY_LEFT}موشک[\u200c\s]?ها(?P<iz>[یي]?){_BOUNDARY_RIGHT}"),
        lambda m: "مووشەکەکانی" if m.group("iz") else "مووشەکەکان",
    ),
    (
        "loanword_mushak_adj_to_mushaki",
        re.compile(rf"{_BOUNDARY_LEFT}موشک[یي]{_BOUNDARY_RIGHT}"),
        "مووشەکی",
    ),
    (
        "loanword_mushak_to_mushak",
        re.compile(rf"{_BOUNDARY_LEFT}موشک{_BOUNDARY_RIGHT}"),
        "مووشەک",
    ),
    (
        "loanword_palayeshgah_to_palawga",
        re.compile(rf"{_BOUNDARY_LEFT}پالا[یي]شگاه[یي]?{_BOUNDARY_RIGHT}"),
        lambda m: "پاڵاوگەی" if m.group(0).endswith(("ی", "ي")) else "پاڵاوگە",
    ),
    (
        "loanword_navgan_to_kashtigel",
        re.compile(rf"{_BOUNDARY_LEFT}ناوگان[یي]?{_BOUNDARY_RIGHT}"),
        lambda m: "کەشتیگەلی" if m.group(0).endswith(("ی", "ي")) else "کەشتیگەل",
    ),
    (
        "loanword_niruhay_to_hezekani",
        re.compile(rf"{_BOUNDARY_LEFT}ن[یي]روها[یي]{_BOUNDARY_RIGHT}"),
        "هێزەکانی",
    ),
    (
        "loanword_maqamat_to_barprsan",
        re.compile(rf"{_BOUNDARY_LEFT}مقامات[یي]?{_BOUNDARY_RIGHT}"),
        lambda m: "بەرپرسانی" if m.group(0).endswith(("ی", "ي")) else "بەرپرسان",
    ),
    (
        "loanword_tahrim_plural_to_szakan",
        re.compile(rf"{_BOUNDARY_LEFT}تحر[یي]م[\u200c\s]?ها(?P<iz>[یي]?){_BOUNDARY_RIGHT}"),
        lambda m: "سزاکانی" if m.group("iz") else "سزاکان",
    ),
    (
        "loanword_tahrim_to_sza",
        re.compile(rf"{_BOUNDARY_LEFT}تحر[یي]م(?P<suf>[یي]|دا|){_BOUNDARY_RIGHT}"),
        lambda m: "سزای" if m.group("suf") in ("ی", "ي") else f"سزا{m.group('suf')}",
    ),
    (
        "loanword_ettelaiya_bayaniyah_to_rageyandraw",
        re.compile(rf"{_BOUNDARY_LEFT}(?:اطلاع[یي][هە]|ب[یي]ان[یي][هە]){_BOUNDARY_RIGHT}"),
        "ڕاگەیەندراو",
    ),
    (
        "loanword_sazman_to_dezgay",
        re.compile(rf"{_BOUNDARY_LEFT}سازمان[یي]?{_BOUNDARY_RIGHT}"),
        "دەزگای",
    ),
    (
        "typo_jabal_lunan_to_jabal_lubnan",
        re.compile(rf"{_BOUNDARY_LEFT}جەبەل\s+لوعنان(?P<suf>[یي]|دا|ەوە|ش|){_BOUNDARY_RIGHT}"),
        r"جەبەل لوبنان\g<suf>",
    ),
    (
        "loanword_lubnan_arabic_to_sorani",
        re.compile(rf"{_BOUNDARY_LEFT}لبنان(?P<suf>[یي]|دا|ەوە|ش|){_BOUNDARY_RIGHT}"),
        r"لوبنان\g<suf>",
    ),
)

# Category patterns for Number Guard semantic matching
_PERCENT_SRC_RE = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(?:%|percent\b|per\s+cent\b|بالمئة|بالمئه|لەسەدا?)", re.IGNORECASE)
_PERCENT_KU_RE = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(?:%|لەسەد(?:ا|دا)?|سەدا?)")

_CURRENCY_SRC_RE = re.compile(
    r"(?:\$|€|£)\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(million|billion|trillion|thousand|m|bn|b|k))?"
    r"|(\d[\d,]*(?:\.\d+)?)\s*(million|billion|trillion)?\s*(?:dollars?|usd|euros?|eur|pounds?|gbp|دولار(?:اً|ا)?|یۆرۆ|دینار|دۆلار)",
    re.IGNORECASE,
)
_CURRENCY_KU_RE = re.compile(
    r"(?:\$|€|£)\s*(\d[\d,]*(?:\.\d+)?)"
    r"|(\d[\d,]*(?:\.\d+)?)\s*(?:ملیۆن|ملیار|تریلیۆن|هەزار)?\s*(?:دۆلار|یۆرۆ|پاوەند|دینار)"
)

_CASUALTY_SRC_RE = re.compile(
    r"(?<!\d)(\d[\d,]*)\s*(?:people\s+)?(?:killed|dead|deaths?|wounded|injured|casualties|victims|hostages|detained|arrested|soldiers\s+killed|troops\s+killed|fighters\s+killed)"
    r"|(?:death\s+toll(?:\s+(?:rises|rose|hits|reaches|climbs)\s+to)?|killed|dead|wounded|injured|مقتل|قتيل|قتلى|جرحى|مصاب|مصابين|شهداء|شهيد|ضحية|ضحايا)\s*(?:[:\-–—]|of|to|reached|at\s+least|more\s+than|over|نحو|أكثر\s+من)?\s*(\d[\d,]*)",
    re.IGNORECASE,
)
_CASUALTY_KU_RE = re.compile(
    r"(?<!\d)(\d[\d,]*)\s*(?:کەس\s+)?(?:کوژراو(?:ن)?|کوژرا|بریندار(?:ن|بوون)?|قوربانی|دەستگیرکرا(?:ن|ون)?|کەس)"
)

_GENERIC_COUNT_RE = re.compile(r"(?<![A-Za-z0-9/:\-])(\d[\d,]*(?:\.\d+)?)(?![A-Za-z0-9/:\-])")

_DIGIT_SCRIPT_NOTE = "ascii"


@dataclass
class ExtractedNumbers:
    """Categorized numeric facts normalized to canonical ASCII strings (no commas)."""

    casualties: list[str] = field(default_factory=list)
    percentages: list[str] = field(default_factory=list)
    currencies: list[str] = field(default_factory=list)
    all_significant: list[str] = field(default_factory=list)


@dataclass
class NumberGuardResult:
    """Outcome of comparing source vs. translated Sorani numeric facts."""

    text: str
    warnings: list[str] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)


@dataclass
class SoraniLintResult:
    """Structured result of running the Sorani Editorial Linter & Number Guard."""

    title: str
    summary: str
    fixes_applied: list[str] = field(default_factory=list)
    number_warnings: list[str] = field(default_factory=list)
    number_corrections: list[str] = field(default_factory=list)
    has_untranslated_leakage: bool = False
    untranslated_markers: list[str] = field(default_factory=list)
    has_partisan_leakage: bool = False
    partisan_terms: list[str] = field(default_factory=list)
    has_foreign_token_leak: bool = False
    foreign_leak_tokens: list[str] = field(default_factory=list)


# Strict post-lint Foreign Token Leak Gate: unmistakable raw Persian/Arabic tokens
# that must NEVER survive into a published Sorani headline or body.
_FOREIGN_TOKEN_LEAK_RE = re.compile(
    rf"{_BOUNDARY_LEFT}("
    r"ن[یي]رو[یي]|"
    r"سپاه|"
    r"لشکر|"
    r"پهپاد|"
    r"موشک[یي]?|"
    r"ارتش|"
    r"خبرگزار[یي]|"
    r"گزارش|"
    r"م[یي][\u200c\s]+(?:شود|شوند)|"
    r"هستند|"
    r"است|"
    r"قوات|"
    r"الج[یي]ش|"
    r"مراسل(?:[ةهە]|ون)?|"
    r"عاجل|"
    r"[أا]علن(?:ت|وا)?|"
    r"تصر[یي]حات|"
    r"م[ؤو]سسات|"
    r"ت[اأئ]س[یي]سات"
    rf"){_BOUNDARY_RIGHT}"
)


def check_foreign_token_leak(title: str, summary: str = "") -> tuple[bool, list[str]]:
    """
    Strict post-lint check for unmistakable raw Persian/Arabic tokens that must NEVER
    be published verbatim in Sorani output. Strips URLs/HTML before scanning with
    whole-word Unicode boundaries so valid Sorani words (e.g. `ڕاست`, `مووشەک`, `ئاست`)
    are never false-flagged.
    """
    found: list[str] = []
    for raw in (title or "", summary or ""):
        if not raw or not raw.strip():
            continue
        plain = _HTML_TAG_RE.sub(" ", _URL_RE.sub(" ", raw))
        for m in _FOREIGN_TOKEN_LEAK_RE.finditer(plain):
            tok = re.sub(r"\s+", " ", m.group(1)).strip()
            if tok and tok not in found:
                found.append(tok)
    return bool(found), found


# Direct multi-word quotations preserved verbatim during partisan term checks/replacements
_DIRECT_QUOTATION_MASK_RE = re.compile(r"«[^»\n]+»|“[^”\n]+”|‘[^’\n]+’|\"[^\"\n]+\"")

# Final Hard Neutrality Guard: catches ANY unattributed partisan spelling variant remaining
_FINAL_PARTISAN_GUARD_RE = re.compile(
    rf"{_BOUNDARY_LEFT}("
    r"دوو?ژمن(?:ی|ى|ێک|ان|انی|ەکە|ەکان)?|"
    r"زایۆن(?:ی|ى|یست|یستی|یستیی|ییەکان|یستەکان)?|"
    r"بەکرێگیراو(?:ان|انی|ەکان|ەکانی)?|"
    r"(?:ال)?عدو|"
    r"دشمن(?:ان|ی)?|"
    r"صهیون(?:ی|ي|یست|یستی|یستي)?"
    rf"){_BOUNDARY_RIGHT}"
)

# Sovereignty violation pattern: `دووژمن سەروەری عێراق دەبەزێنێت` -> neutral external attacks or explicit actor
_UNATTRIBUTED_ENEMY_SOVEREIGNTY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?:دوو?ژمن(?:ان)?|العدو|دشمن)\s+سەروەری[یى]?\s+"
    rf"(?P<target>[\u0621-\u064A\u0671-\u06D5]+)\s+(?P<verb>دەبەزێنێت|پێشێل\s+دەکات){_BOUNDARY_RIGHT}"
)
_UNATTRIBUTED_ENEMY_FORCES_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?P<head>هێرشەکان[یى]|هێرش[یى]|بۆردومانەکان[یى]|بۆردومان[یى]|تۆپباران[یى]|"
    rf"فڕۆکە(?: جەنگییە)?کان[یى]|درۆنەکان[یى]|موو?شەکەکان[یى]|"
    rf"هێزەکان[یى]|سوپا[یى]|پێگەکان[یى]|بنکەکان[یى])\s+(?:دوو?ژمن(?:ان)?|العدو|دشمن){_BOUNDARY_RIGHT}"
)
_UNATTRIBUTED_STANDALONE_ENEMY_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?:دوو?ژمن(?:ی|ى|ان|ەکە)?|العدو|دشمن){_BOUNDARY_RIGHT}"
)

_EXPLICIT_ACTOR_GROUNDING_SPECS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ئەمریکا", re.compile(r"(?:\bUS\b|(?i:\b(?:u\.s\.|usa|united\s+states|american|pentagon|centcom)\b)|ئەمریکا|ئەمریکی|أمريكا|الأمريكي|آمریکا)")),
    ("ئیسرائیل", re.compile(r"(?i)(?:\b(?:israel|israeli|idf)\b|ئیسرائیل|إسرائيل|اسرائيل|اسرائیل|الصهيوني|صهیونیست)")),
    ("تورکیا", re.compile(r"(?i)(?:\b(?:turkey|turkish|ankara)\b|تورکیا|تركيا|ترکیه)")),
    ("ئێران", re.compile(r"(?i)(?:\b(?:iran|iranian|irgc|tehran)\b|ئێران|إيران|ایران)")),
)


def _mask_multiword_quotes(text: str) -> tuple[str, dict[str, str]]:
    placeholders: dict[str, str] = {}

    def _mask(match: re.Match[str]) -> str:
        quoted = match.group(0)
        inner = quoted[1:-1].strip()
        if not inner or (len(inner.split()) < 2 and len(inner) < 24):
            return quoted
        tok = f"\uE004LQT{len(placeholders)}\uE005"
        placeholders[tok] = quoted
        return tok

    return _DIRECT_QUOTATION_MASK_RE.sub(_mask, text), placeholders


def _unmask_multiword_quotes(text: str, placeholders: dict[str, str]) -> str:
    out = text
    for tok, orig in placeholders.items():
        out = out.replace(tok, orig)
    return out


def _resolve_explicit_actor_from_source(source_text: str, *, exclude_target: str = "") -> str:
    """Return an unambiguous single foreign actor explicitly present in `source_text` (excluding `exclude_target`)."""
    if not (source_text or "").strip():
        return ""
    target_norm = (exclude_target or "").strip()
    matched: list[str] = []
    for ku_actor, pat in _EXPLICIT_ACTOR_GROUNDING_SPECS:
        if target_norm and (ku_actor == target_norm or ku_actor in target_norm or target_norm in ku_actor):
            continue
        if pat.search(source_text):
            matched.append(ku_actor)
    return matched[0] if len(matched) == 1 else ""


def neutralize_all_partisan_variants(text: str, *, source_text: str = "") -> tuple[str, list[str]]:
    """
    Bulletproof deterministic neutralizer catching ALL Sorani/Arabic/Persian partisan variants
    (including double-waw `دووژمن`/`دووژمنی`, single-waw `دوژمن`/`دوژمنی`, `رژێمی زایۆنی`,
    `ڕژێمی زایۆنی`, `زایۆنیستی`, `بەکرێگیراوانی`, `العدو`, `دشمن`, `صهیونی`) while preserving
    URLs and legitimate direct multi-word quotations.
    """
    if not text or not text.strip():
        return text or "", []
    from processing.neutrality_sanitizer import apply_universal_sorani_neutralizer

    protected, urls = _protect_urls(text)
    masked, quote_map = _mask_multiword_quotes(protected)
    fixes: list[str] = []

    work = apply_universal_sorani_neutralizer(masked)
    if work != masked:
        fixes.append("partisan_epithet_neutralized")

    # Handle unattributed sovereignty violation (`دووژمن سەروەری عێراق دەبەزێنێت`)
    def _sub_sovereignty(m: re.Match[str]) -> str:
        target = m.group("target")
        verb = m.group("verb")
        actor = _resolve_explicit_actor_from_source(source_text, exclude_target=target)
        if actor:
            return f"{actor} سەروەری {target} {verb}"
        plural_verb = "دەبەزێنن" if verb == "دەبەزێنێت" else "پێشێل دەکەن"
        return f"هێرشە دەرەکییەکان سەروەری {target} {plural_verb}"

    after_sov = _UNATTRIBUTED_ENEMY_SOVEREIGNTY_RE.sub(_sub_sovereignty, work)
    if after_sov != work:
        work = after_sov
        fixes.append("unattributed_enemy_sovereignty_neutralized")

    # Handle unattributed enemy force/attack possessives (`هێرشەکانی دووژمن`, `هێزەکانی دووژمن`, etc.)
    def _sub_forces(m: re.Match[str]) -> str:
        head = m.group("head")
        actor = _resolve_explicit_actor_from_source(source_text)
        if actor:
            return f"{head} {actor}"
        if head.startswith("هێرشەکان"):
            return "هێرشە دەرەکییەکان"
        if head.startswith("هێرش"):
            return "هێرشی دەرەکی"
        if head.startswith("بۆردومانەکان"):
            return "بۆردومانە دەرەکییەکان"
        if head.startswith("بۆردومان"):
            return "بۆردومانی دەرەکی"
        if head.startswith("تۆپباران"):
            return "تۆپبارانی دەرەکی"
        if head.startswith("فڕۆکە"):
            return "فڕۆکە جەنگییەکان"
        if head.startswith("درۆن"):
            return "درۆنەکان"
        if head.startswith("موو") or head.startswith("موشەک"):
            return "مووشەکەکان"
        if head.startswith("هێزەکان"):
            return "هێزە دەرەکییەکان"
        if head.startswith("پێگەکان"):
            return "پێگە سەربازییەکان"
        if head.startswith("بنکەکان"):
            return "بنکە سەربازییەکان"
        return "لایەنی بەرامبەر"

    after_forces = _UNATTRIBUTED_ENEMY_FORCES_RE.sub(_sub_forces, work)
    if after_forces != work:
        work = after_forces
        fixes.append("unattributed_enemy_forces_neutralized")

    # Handle any remaining standalone unattributed `دووژمن`/`دوژمن`/`العدو`/`دشمن`
    def _sub_standalone(m: re.Match[str]) -> str:
        actor = _resolve_explicit_actor_from_source(source_text)
        return actor if actor else "لایەنی بەرامبەر"

    after_bare = _UNATTRIBUTED_STANDALONE_ENEMY_RE.sub(_sub_standalone, work)
    if after_bare != work:
        work = after_bare
        fixes.append("standalone_enemy_neutralized")

    # Re-apply universal neutralizer once more to ensure idempotency on any residual variant
    work = apply_universal_sorani_neutralizer(work)
    restored = _restore_urls(_unmask_multiword_quotes(work, quote_map), urls)
    return restored, _dedupe_preserve_order(fixes)


def check_final_neutrality_guard(title: str, summary: str = "") -> tuple[bool, list[str]]:
    """
    Final hard neutrality guard executed right before Telegram send:
    Returns `(True, matched_terms)` if any unattributed partisan word (`دووژمن`, `دوژمن`,
    `زایۆنی`, `بەکرێگیراو`, `العدو`, `دشمن`, `صهیونی`) still remains outside direct quotations.
    """
    found: list[str] = []
    for part in (title or "", summary or ""):
        if not part.strip():
            continue
        plain = _HTML_TAG_RE.sub(" ", _URL_RE.sub(" ", part))
        masked, _ = _mask_multiword_quotes(plain)
        for m in _FINAL_PARTISAN_GUARD_RE.finditer(masked):
            found.append(m.group(1))
    deduped = _dedupe_preserve_order(found)
    return (len(deduped) > 0), deduped


# Raw source domain watermarks/lines (Iranian, Arabic, & regional wire domains)
_KNOWN_NEWS_WATERMARK_DOMAINS_ALT = (
    r"mehrnews\.com|farsnews\.(?:ir|com)|irna\.ir|tasnimnews\.com|isna\.ir|"
    r"yjc\.(?:ir|news)|mashreghnews\.ir|tabnak\.ir|entekhab\.ir|khabaronline\.ir|"
    r"khabarfouri\.(?:com|ir)|hamshahri(?:online)?\.ir|alalam\.ir|presstv\.(?:ir|com)|"
    r"nournews\.ir|defapress\.ir|borna\.news|ilna\.ir|rokna\.net|jamaran\.news|"
    r"almayadeen\.net|almanar\.com\.lb|baghdadtoday\.news|shafaq\.com|rudaw\.net|"
    r"kurdistan24\.net|basnews\.com"
)
_RAW_NEWS_DOMAIN_WATERMARK_RE = re.compile(
    rf"(?:(?:🌐|🔗|📡)?\s*(?:سەرچاوە|منبع|المصدر|source|via)?\s*[:：\-–—]?\s*)?"
    rf"(?:https?://)?(?:www\.)?(?:{_KNOWN_NEWS_WATERMARK_DOMAINS_ALT})(?:/[^\s<>\"')]*)?",
    re.IGNORECASE,
)
_STANDALONE_BARE_DOMAIN_LINE_RE = re.compile(
    r"(?m)^\s*(?:[🌐🔗📡@•▪▫🔘\-–—|]+\s*)*"
    r"(?:www\.)?[a-z0-9][a-z0-9\-]{1,40}\.(?:com|ir|net|org|news|tv|info|co\.uk)(?:/[^\s]*)?"
    r"\s*$",
    re.IGNORECASE,
)

# Stray leading source bullets / symbols stripped from headlines before flags/prefixes
_STRAY_LEADING_SYMBOLS_RE = re.compile(
    r"^(?:[\s\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]*"
    r"(?:🔘|▪️|▫️|▶️|◀️|◾|◽|◼️|◻️|🔺|🔻|🔹|🔸|📌|📍|📢|📣|"
    r"[•·‣⁃▪▫▶►●○■□◆◇»«*]|[-–—−]+(?=\s)))+\s*"
)

# Legitimate Sorani adverbial reduplications preserved when cleaning duplicate consecutive words
_ALLOWED_SORANI_REDUPLICATIONS: frozenset[str] = frozenset({
    "وردە", "کەم", "پلە", "جار", "هێواش", "تکە", "پۆل", "پارچە", "دڵۆپ",
})
_CONSECUTIVE_DUPLICATE_WORD_RE = re.compile(
    rf"{_BOUNDARY_LEFT}([\u0621-\u064A\u0671-\u06D5]{{2,}})\s+\1{_BOUNDARY_RIGHT}"
)

# Dangling preposition / clause-opener at the end of a truncated headline
_DANGLING_HEADLINE_PREPOSITION_RE = re.compile(
    rf"(?:^|\s)(?:جگە\s+لە|بەپێی|بەهۆی|لەگەڵ|لەسەر|لەبارەی|سەبارەت\s+بە|دژی|لە|بۆ|کە|بە|و|یان)"
    r"\s*[.…:؛،,\-–—]*\s*$"
)

# Strictly non-Sorani Persian & Arabic markers for the hard untranslated-language publish gate
_UNTRANSLATED_PERSIAN_PHRASE_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?:"
    r"سفر\s+ب[هە]|بر\s*باد|"
    r"می[\u200c\s]+(?:شود|شوند|کند|کنند|گوید|گویند|باشد|دهد|دهند|تواند|توانند)|"
    r"نمی[\u200c\s]+(?:شود|کند|تواند)|"
    r"خبر\s+داد(?:ند)?|گزارش\s+داد(?:ند)?|اعلام\s+کرد(?:ند)?|"
    r"رسان[هە][\u200c\s]+ها(?:ی|یی)?|وابست[هە]\s+ب[هە]|"
    r"ادام[هە]\s+حملات|در\s+حال|اظهار\s+داشت(?:ند)?|بر\s+اساس|"
    r"خاطر\s*نشان"
    rf"){_BOUNDARY_RIGHT}"
)
_UNTRANSLATED_PERSIAN_WORD_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?:"
    r"که|را|از|در|است|هست|هستند|نیست|بود|شد|شود|شده|شدند|شوند|دادند|کردند|داشتند|گفتند|"
    r"خواهد|خواهند|قهرمانان|قهرمانانی|دشمن|دشمنان|موشکی|موشک|رویای|رؤیای|"
    r"پایتخت|عربستان|"
    r"این|آن|آنها|آن‌ها|برای|درباره|امروز|دیروز|گذشته|آینده|کشور|کشورهای|"
    r"ارتش|نیروهای|مسلح|گزارش|افزود|گفت|تاکید|سفر"
    rf"){_BOUNDARY_RIGHT}"
)
_UNTRANSLATED_ARABIC_WORD_RE = re.compile(
    rf"{_BOUNDARY_LEFT}(?:"
    r"في|على|إلى|الى|عن|منذ|خلال|عبر|حيث|بينما|الذي|التي|الذين|هذا|هذه|ذلك|تلك|"
    r"أعلنت|اعلنت|أفادت|افادت|قالت|أكدت|اكدت|أشارت|اشارت|بحسب|وفقاً|وفقا"
    rf"){_BOUNDARY_RIGHT}"
)
_ARABIC_KURDISH_WORD_TOKEN_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D5\u200C]{2,}")

# Major countries for post-translation headline entity consistency grounding check
# Tuple: (canonical_key, sorani_headline_forms, grounding_pattern_in_source_or_summary)
_MAJOR_COUNTRY_GROUNDING_SPECS: tuple[tuple[str, tuple[str, ...], re.Pattern[str]], ...] = (
    (
        "iraq",
        ("عێراق", "ئێراق"),
        re.compile(
            r"(?i)(?:\b(?:iraq|iraqi|iraqis|baghdad|basra|mosul|anbar|najaf|karbala|kirkuk|nineveh|pmf|hashd|sudani)\b|"
            r"عێراق|ئێراق|العراق|عراق|بەغدا|بغداد|بەسرە|البصرة|بصره|مووسڵ|موسڵ|الموصل|ئەنبار|الأنبار|"
            r"نەجەف|النجف|کەربەلا|كربلاء|حەشد|الحشد|سوودانی|السوداني)"
        ),
    ),
    (
        "iran",
        ("ئێران",),
        re.compile(
            r"(?i)(?:\b(?:iran|iranian|iranians|tehran|isfahan|shiraz|tabriz|mashhad|urmia|irgc|khamenei|pezeshkian|araghchi|natanz|bushehr|hormuz)\b|"
            r"ئێران|إيران|ايران|ایران|تاران|تەهران|طهران|تهران|ئەسفەهان|أصفهان|اصفهان|مەشهەد|مشهد|تەورێز|تبریز|"
            r"ورمێ|ارومیه|سپای\s+پاسداران|سوپای\s+پاسداران|الحرس\s+الثوري|سپاه|خامنەیی|خامنئي|خامنه|"
            r"پزیشکیان|پزشکیان|بزشكيان|عەراقچی|عراقجي|عراقچی|ئازەربایجانی\s+(?:ڕۆژئاوا|ڕۆژهەڵات)|آذربایجان\s+(?:غربی|شرقی))"
        ),
    ),
    (
        "turkey",
        ("تورکیا",),
        re.compile(
            r"(?i)(?:\b(?:turkey|türkiye|turkiye|turkish|ankara|istanbul|erdogan|erdoğan|incirlik|mit)\b|"
            r"تورکیا|تورکی|تركيا|ترکیه|تركي|ئەنقەرە|ئەنکەرە|أنقرة|آنکارا|ئیستەنبوڵ|ئەستەنبوڵ|إسطنبول|استانبول|"
            r"ئەردۆغان|ئەردۆگان|أردوغان|اردوغان)"
        ),
    ),
    (
        "syria",
        ("سووریا", "سوریا"),
        re.compile(
            r"(?i)(?:\b(?:syria|syrian|syrians|damascus|aleppo|idlib|homs|hama|latakia|tartous|tartus|deir\s+ez-zor|raqqa)\b|"
            r"سووریا|سوریا|سوريا|سورية|سوریه|دیمەشق|دمشق|حەلەب|حلب|ئیدلیب|إدلب|ادلب|حومس|حمص|حەما|حماة|"
            r"لازقیە|اللاذقية|تەرتووس|تەرتوس|طرطوس)"
        ),
    ),
    (
        "lebanon",
        ("لوبنان",),
        re.compile(
            r"(?i)(?:\b(?:lebanon|lebanese|beirut|hezbollah|hizbollah|dahiyeh|baalbek|litani|unifil)\b|"
            r"لوبنان|لبنان|بەیروت|بەیرووت|بيروت|بیروت|حیزبوڵڵا|حزبوڵڵا|حزب\s*الله|بەعلەبەک|بعلبك|لیتانی|الليطاني)"
        ),
    ),
    (
        "yemen",
        ("یەمەن",),
        re.compile(
            r"(?i)(?:\b(?:yemen|yemeni|yemenis|sanaa|sana'a|aden|taiz|hodeidah|hudaydah|marib|houthi|houthis|ansarallah|ansar\s+allah)\b|"
            r"یەمەن|اليمن|یمن|سەنعا|صنعاء|صنعا|عەدەن|عدن|تەعز|تعز|حودەیدە|الحديدة|مەئریب|مأرب|"
            r"حووسی|حوسی|الحوثي|الحوثيون|حوثی|ئەنساروڵڵا|أنصار\s*الله|انصارالله)"
        ),
    ),
    (
        "usa",
        ("ئەمریکا", "ئەمەریکا"),
        re.compile(
            r"(?i)(?:\b(?:united\s+states|u\.s\.a\.?|u\.s\.|usa|us|america|american|americans|washington|white\s+house|pentagon|centcom|trump|biden|state\s+department|cia)\b|"
            r"ئەمریکا|ئەمەریکا|أمريكا|امريكا|أميركا|آمریکا|الولايات\s+المتحدة|ویلایەتە\s+یەکگرتووەکان|"
            r"واشنتۆن|واشنتن|واشنطن|کۆشکی\s+سپی|البيت\s+الأبيض|کاخ\s+سفید|پنتاگۆن|پێنتاگۆن|البنتاغون|پنتاگون|"
            r"سێنتکۆم|سنتكوم|ترەمپ|ترامپ|ترامب|ترمب|بایدن|بايدن)"
        ),
    ),
    (
        "russia",
        ("ڕووسیا", "روسیا", "رووسیا"),
        re.compile(
            r"(?i)(?:\b(?:russia|russian|russians|moscow|kremlin|putin|lavrov|ryazan)\b|"
            r"ڕووسیا|روسیا|رووسیا|روسيا|روسیه|مۆسکۆ|موسكو|مسکو|کرێملین|الكرملين|کرملین|پوتین|پووتین|بوتين|لاڤرۆڤ|لافروف)"
        ),
    ),
)


def strip_raw_source_domains(text: str) -> tuple[str, bool]:
    """Strip raw source domain watermarks/lines (`mehrnews.com`, `farsnews.ir`, `irna.ir`, `tasnimnews.com`, etc.)."""
    if not text:
        return "", False
    work = _STANDALONE_BARE_DOMAIN_LINE_RE.sub("", text)
    work = _RAW_NEWS_DOMAIN_WATERMARK_RE.sub("", work)
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in work.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return cleaned, (cleaned != text.strip())


def strip_stray_leading_symbols(text: str) -> tuple[str, bool]:
    """Strip stray leading source bullets/symbols (`🔘`, `▪️`, `▫️`, `▶️`, `•`, `- `, `— `) from a headline or line."""
    if not text:
        return "", False
    work = text.strip()
    for _ in range(4):
        updated = _STRAY_LEADING_SYMBOLS_RE.sub("", work).strip()
        if updated == work:
            break
        work = updated
    return work, (work != text.strip())


def clean_duplicate_consecutive_words(text: str) -> tuple[str, bool]:
    """Clean duplicate consecutive Sorani/Arabic words (`جەژنی جەژنی` -> `جەژنی`) while keeping valid reduplications."""
    if not text:
        return "", False
    changed = False

    def _sub(match: re.Match[str]) -> str:
        nonlocal changed
        word = match.group(1)
        if word in _ALLOWED_SORANI_REDUPLICATIONS:
            return match.group(0)
        changed = True
        return word

    work = text
    for _ in range(3):
        prev = work
        work = _CONSECUTIVE_DUPLICATE_WORD_RE.sub(_sub, work)
        if work == prev:
            break
    return work, changed


def has_dangling_headline_preposition(headline: str) -> bool:
    """Return True if `headline` is truncated on a dangling preposition/conjunction (`جگە لە`, `لە`, `بۆ`, `کە`)."""
    clean = (headline or "").strip()
    if not clean:
        return False
    return bool(_DANGLING_HEADLINE_PREPOSITION_RE.search(clean))


def repair_dangling_headline(headline: str, summary: str = "") -> tuple[str, bool]:
    """
    Attempt to repair a headline truncated on a dangling preposition (`جگە لە`, `لە`, `بۆ`, `کە`)
    using the first complete sentence of `summary` when available.
    """
    clean_h = (headline or "").strip()
    if not clean_h or not has_dangling_headline_preposition(clean_h):
        return clean_h, False

    clean_s = (summary or "").strip()
    if clean_s:
        first_para = re.split(r"\n\s*\n", clean_s)[0].strip()
        sent_match = re.split(r"(?<![0-9٠-٩۰-۹])[.!؟]+(?![0-9٠-٩۰-۹])\s+", first_para, maxsplit=1)
        first_sent = (sent_match[0] if sent_match else first_para).strip().rstrip(".!؟")
        stem = _DANGLING_HEADLINE_PREPOSITION_RE.sub("", clean_h).strip(" .…:؛،,-–—")
        if (
            first_sent
            and len(first_sent) <= 240
            and not has_dangling_headline_preposition(first_sent)
            and (not stem or stem[: min(18, len(stem))] in first_sent)
        ):
            return first_sent, True

    return clean_h, False


def detect_untranslated_persian_arabic(text: str) -> tuple[bool, list[str]]:
    """
    Hard gate against untranslated or half-translated Persian/Arabic text:
    Returns `(True, matched_markers)` if `text` contains >= 3 non-Sorani Persian/Arabic
    function words/phrases or > 25% non-Sorani Persian/Arabic marker structure.
    """
    if not text or not text.strip():
        return False, []

    plain = _HTML_TAG_RE.sub(" ", _URL_RE.sub(" ", text))
    plain = _RAW_NEWS_DOMAIN_WATERMARK_RE.sub(" ", plain)
    norm = plain.replace("ك", "ک").replace("ي", "ی")

    markers: list[str] = []
    for m in _UNTRANSLATED_PERSIAN_PHRASE_RE.finditer(norm):
        markers.append(re.sub(r"\s+", " ", m.group(0)).strip())
    for m in _UNTRANSLATED_PERSIAN_WORD_RE.finditer(norm):
        markers.append(m.group(0).strip())
    for m in _UNTRANSLATED_ARABIC_WORD_RE.finditer(plain):
        markers.append(m.group(0).strip())

    if not markers:
        return False, []

    # Deduplicate marker occurrences vs distinct list for clear logging while counting total marker tokens
    total_words = len(_ARABIC_KURDISH_WORD_TOKEN_RE.findall(norm))
    marker_token_count = len(markers)
    distinct_markers = _dedupe_preserve_order(markers)

    if marker_token_count >= 3 or len(distinct_markers) >= 3:
        return True, distinct_markers
    if total_words >= 4 and marker_token_count >= 2 and (marker_token_count / total_words) > 0.25:
        return True, distinct_markers
    return False, distinct_markers


def strip_hallucinated_headline_countries(
    translated_title: str,
    *,
    source_text: str = "",
    translated_summary: str = "",
) -> tuple[str, list[str]]:
    """
    Post-translation entity consistency check:
    If a major country name (`عێراق`, `ئێران`, `تورکیا`, `سوریا`, `لوبنان`, `یەمەن`, `ئەمریکا`, `ڕووسیا`)
    appears in `translated_title` but is absent from BOTH `source_text` and `translated_summary`,
    strip that hallucinated country (e.g., `هێزەکانی عێراق و یەمەن` -> `هێزەکانی یەمەن`).
    """
    if not translated_title or not translated_title.strip():
        return translated_title or "", []
    # Require grounding context so standalone headline-only calls without source/summary are untouched
    if not (source_text or "").strip() and not (translated_summary or "").strip():
        return translated_title, []
    if not (source_text or "").strip():
        return translated_title, []

    grounding_blob = f"{source_text} {translated_summary}"
    work = translated_title
    stripped_countries: list[str] = []

    for country_key, ku_forms, grounding_re in _MAJOR_COUNTRY_GROUNDING_SPECS:
        forms_alt = "|".join(re.escape(f) for f in sorted(ku_forms, key=len, reverse=True))
        title_country_re = re.compile(
            rf"{_BOUNDARY_LEFT}(?:{forms_alt})(?:یی?|ەکان|دا|ەوە|یش)?{_BOUNDARY_RIGHT}"
        )
        if not title_country_re.search(work):
            continue
        if grounding_re.search(grounding_blob):
            continue

        before = work
        # 1. Coordinated `<country> و <other>` -> `<other>` (e.g. `هێزەکانی عێراق و یەمەن` -> `هێزەکانی یەمەن`)
        work = re.sub(
            rf"{_BOUNDARY_LEFT}(?:{forms_alt})(?:یی?)?\s+و\s+",
            "",
            work,
        )
        # 2. Coordinated `<other> و <country>` -> `<other>` (e.g. `هێزەکانی یەمەن و عێراق` -> `هێزەکانی یەمەن`)
        work = re.sub(
            rf"\s+و\s+(?:{forms_alt})(?:یی?|دا|ەوە|یش)?{_BOUNDARY_RIGHT}",
            "",
            work,
        )
        # 3. Comma-separated `<country>، ` or `، <country>`
        work = re.sub(
            rf"{_BOUNDARY_LEFT}(?:{forms_alt})(?:یی?)?\s*[،,]\s*",
            "",
            work,
        )
        work = re.sub(
            rf"\s*[،,]\s*(?:{forms_alt})(?:یی?|دا|ەوە|یش)?{_BOUNDARY_RIGHT}",
            "",
            work,
        )
        # 4. Prepositional `لە/بۆ/دژی <country>` when still lingering
        if title_country_re.search(work):
            work = re.sub(
                rf"{_BOUNDARY_LEFT}(?:لە|بۆ|دژی)\s+(?:{forms_alt})(?:دا|ەوە)?{_BOUNDARY_RIGHT}",
                "",
                work,
            )
        # 5. Strip leading flag emojis if any were pre-attached so flags recompute cleanly
        if work != before:
            work = re.sub(r"^(?:[\U0001F1E6-\U0001F1FF]{2}\s*)+", "", work)
            work = re.sub(r"[ \t]{2,}", " ", work).strip(" ،,-–—|")
            stripped_countries.append(country_key)

    return (work if work.strip() else translated_title), stripped_countries


def _protect_urls(text: str) -> tuple[str, list[str]]:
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


def _normalize_num_token(raw: str) -> str:
    cleaned = (raw or "").translate(_TO_ASCII_DIGITS).replace(",", "").strip()
    if not cleaned:
        return ""
    if "." in cleaned:
        left, right = cleaned.split(".", 1)
        right = right.rstrip("0")
        return f"{left}.{right}" if right else left
    return cleaned.lstrip("0") or "0"


def _is_year_like(num: str) -> bool:
    if not num.isdigit() or len(num) != 4:
        return False
    val = int(num)
    return 1990 <= val <= 2040


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it and it not in seen:
            seen.add(it)
            out.append(it)
    return out


def _format_like_existing_digit_script(num_ascii: str, reference_match: str) -> str:
    """Preserve whether the translated Sorani text uses Kurdish digits (٠-٩) or ASCII (0-9)."""
    if any(ch in "٠١٢٣٤٥٦٧٨٩" for ch in (reference_match or "")):
        return num_ascii.translate(_TO_KURDISH_DIGITS)
    return num_ascii


def normalize_numerals_to_ascii(text: str) -> str:
    """Fast str.translate pass converting all Persian (`۰-۹`) and Arabic-Indic (`٠-٩`) numerals to ASCII (`0-9`)."""
    if not text:
        return ""
    return text.translate(_TO_ASCII_DIGITS)


def normalize_stray_arabic_chars(text: str) -> tuple[str, list[str]]:
    """
    Normalize stray Arabic letters and Persian/Arabic-Indic numerals in Sorani copy while preserving URLs:
      - `ي` / `ى` -> `ی`
      - `ك` -> `ک`
      - `ة` -> `ە`
      - `۰-۹` / `٠-٩` -> `0-9`
      - Trailing Arabic `ه` (U+0647) on known Sorani nouns/countries -> `ە` (U+06D5)
    """
    if not text:
        return "", []
    fixes: list[str] = []
    protected, urls = _protect_urls(text)
    out = protected

    ascii_digits_out = normalize_numerals_to_ascii(out)
    if ascii_digits_out != out:
        out = ascii_digits_out
        fixes.append("numerals_normalized_to_ascii")

    if "ي" in out or "ى" in out:
        out = out.replace("ي", "ی").replace("ى", "ی")
        fixes.append("arabic_ya_to_sorani_ya")
    if "ك" in out:
        out = out.replace("ك", "ک")
        fixes.append("arabic_kaf_to_sorani_kaf")
    if "ة" in out:
        out = out.replace("ة", "ە")
        fixes.append("arabic_taa_marbuta_to_sorani_ae")

    # Normalize standalone Arabic/Persian `که` -> `کە`, `به` -> `بە`, `له` -> `لە`
    standalone_heh_fixed = False
    for bad_particle, good_particle in (("که", "کە"), ("به", "بە"), ("له", "لە")):
        if bad_particle in out:
            pat_particle = re.compile(rf"{_BOUNDARY_LEFT}{re.escape(bad_particle)}{_BOUNDARY_RIGHT}")
            new_out = pat_particle.sub(good_particle, out)
            if new_out != out:
                out = new_out
                standalone_heh_fixed = True
    if standalone_heh_fixed:
        fixes.append("standalone_persian_heh_particle_to_sorani_ae")

    # Normalize trailing U+0647 on known Sorani words/countries/suffixes
    trailing_fixed = False
    for bad in _TRAILING_HA_SORANI_WORDS:
        if bad in out:
            good = bad[:-1] + "ە"
            pat = re.compile(rf"{_BOUNDARY_LEFT}{re.escape(bad)}{_BOUNDARY_RIGHT}")
            new_out = pat.sub(good, out)
            if new_out != out:
                out = new_out
                trailing_fixed = True

    # Also fix common Sorani country/place endings `-یە`/`-ییە` mistakenly written with trailing `ه`
    # when surrounded by Kurdish text (avoid touching pure Arabic words like `الله` / `هذه`).
    new_out = re.sub(
        rf"([\u0621-\u064A\u0671-\u06D5]{{2,}})(?:یه|یە|یّه){_BOUNDARY_RIGHT}",
        lambda m: (m.group(0)[:-1] + "ە") if m.group(0).endswith("ه") else m.group(0),
        out,
    )
    if new_out != out:
        out = new_out
        trailing_fixed = True

    if trailing_fixed:
        fixes.append("trailing_arabic_ha_to_sorani_ae")

    return _restore_urls(out, urls), fixes


def fix_literal_ai_slips(text: str) -> tuple[str, list[str]]:
    """Deterministically repair known literal MT / AI Sorani calques."""
    if not text:
        return "", []
    fixes: list[str] = []
    protected, urls = _protect_urls(text)
    out = protected
    for fix_name, pat, repl in _LITERAL_AI_SLIPS:
        new_out = pat.sub(repl, out)
        if new_out != out:
            out = new_out
            fixes.append(fix_name)
    return _restore_urls(out, urls), fixes


def extract_key_numbers(text: str, *, is_sorani: bool = False) -> ExtractedNumbers:
    """
    Extract categorized numeric values (casualties, percentages, currencies, and
    other significant counts) normalized to ASCII digits with commas removed.
    """
    if not text:
        return ExtractedNumbers()
    plain = _HTML_TAG_RE.sub(" ", _URL_RE.sub(" ", text))
    norm = plain.translate(_TO_ASCII_DIGITS)

    percentages: list[str] = []
    pct_pat = _PERCENT_KU_RE if is_sorani else _PERCENT_SRC_RE
    for m in pct_pat.finditer(norm):
        val = _normalize_num_token(m.group(1))
        if val:
            percentages.append(val)

    currencies: list[str] = []
    cur_pat = _CURRENCY_KU_RE if is_sorani else _CURRENCY_SRC_RE
    for m in cur_pat.finditer(norm):
        raw_val = m.group(1) or m.group(2) if is_sorani else (m.group(1) or m.group(3))
        val = _normalize_num_token(raw_val or "")
        if val:
            currencies.append(val)

    casualties: list[str] = []
    cas_pat = _CASUALTY_KU_RE if is_sorani else _CASUALTY_SRC_RE
    for m in cas_pat.finditer(norm):
        raw_val = m.group(1) if is_sorani else (m.group(1) or m.group(2))
        val = _normalize_num_token(raw_val or "")
        if val and val != "0" and not _is_year_like(val):
            casualties.append(val)

    all_sig: list[str] = []
    for m in _GENERIC_COUNT_RE.finditer(norm):
        val = _normalize_num_token(m.group(1))
        if not val or _is_year_like(val):
            continue
        # Skip single digits 0/1 unless categorized above to avoid article-vs-number noise
        if val in ("0", "1") and val not in percentages and val not in currencies and val not in casualties:
            continue
        all_sig.append(val)

    return ExtractedNumbers(
        casualties=_dedupe_preserve_order(casualties),
        percentages=_dedupe_preserve_order(percentages),
        currencies=_dedupe_preserve_order(currencies),
        all_significant=_dedupe_preserve_order(all_sig),
    )


def _replace_single_slot_number(
    text: str,
    pattern: re.Pattern[str],
    wrong_ascii: str,
    correct_ascii: str,
) -> tuple[str, bool]:
    """
    Replace `wrong_ascii` with `correct_ascii` inside a single unambiguous semantic match
    while preserving the translation's existing digit script (Kurdish vs ASCII).
    """
    replaced = False

    def _sub(match: re.Match[str]) -> str:
        nonlocal replaced
        if replaced:
            return match.group(0)
        full = match.group(0)
        ascii_full = full.translate(_TO_ASCII_DIGITS)
        if wrong_ascii not in ascii_full.replace(",", ""):
            return full
        # Find the exact numeric span inside match
        num_span = re.search(r"\d[\d,\.]*", full)
        if not num_span:
            return full
        raw_tok = num_span.group(0)
        if _normalize_num_token(raw_tok) != wrong_ascii:
            return full
        target_tok = _format_like_existing_digit_script(correct_ascii, raw_tok)
        replaced = True
        return f"{full[:num_span.start()]}{target_tok}{full[num_span.end():]}"

    return pattern.sub(_sub, text), replaced


def run_number_guard(
    source_text: str,
    translated_text: str,
    *,
    context_label: str = "",
) -> NumberGuardResult:
    """
    Compare key numbers between source text and translated Sorani text.
    - Logs structured warnings for missing or mismatched percentages, currencies, casualties,
      or major numeric figures.
    - Auto-preserves exact source figure ONLY when the mismatch is unambiguous (exactly
      one mismatched number in the same semantic slot).
    """
    if not (source_text or "").strip() or not (translated_text or "").strip():
        return NumberGuardResult(text=translated_text or "")

    src_nums = extract_key_numbers(source_text, is_sorani=False)
    tr_nums = extract_key_numbers(translated_text, is_sorani=True)

    # Full normalized set of all digits present anywhere in translation (for cross-slot check)
    tr_all_set = set(tr_nums.all_significant) | set(tr_nums.casualties) | set(tr_nums.percentages) | set(tr_nums.currencies)
    # Include raw digit occurrences (so e.g. '1' or Kurdish-script counts still register)
    tr_raw_digits = {
        _normalize_num_token(m.group(0))
        for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", _HTML_TAG_RE.sub(" ", translated_text).translate(_TO_ASCII_DIGITS))
    }
    tr_all_set |= tr_raw_digits

    out_text = translated_text
    warnings: list[str] = []
    corrections: list[str] = []

    slot_specs: tuple[tuple[str, list[str], list[str], re.Pattern[str]], ...] = (
        ("percentage", src_nums.percentages, tr_nums.percentages, re.compile(r"[\d٠-٩۰-۹]+(?:[.,][\d٠-٩۰-۹]+)?\s*(?:%|لەسەد(?:ا|دا)?|سەدا?)")),
        ("currency", src_nums.currencies, tr_nums.currencies, re.compile(r"(?:\$|€|£)\s*[\d٠-٩۰-۹][\d٠-٩۰-۹,]*(?:\.[\d٠-٩۰-۹]+)?|[\d٠-٩۰-۹][\d٠-٩۰-۹,]*(?:\.[\d٠-٩۰-۹]+)?\s*(?:ملیۆن|ملیار|تریلیۆن|هەزار)?\s*(?:دۆلار|یۆرۆ|پاوەند|دینار)")),
        ("casualty", src_nums.casualties, tr_nums.casualties, re.compile(r"[\d٠-٩۰-۹][\d٠-٩۰-۹,]*\s*(?:کەس\s+)?(?:کوژراو(?:ن)?|کوژرا|بریندار(?:ن|بوون)?|قوربانی|دەستگیرکرا(?:ن|ون)?|کەس)")),
    )

    for slot_name, src_vals, tr_vals, ku_slot_pat in slot_specs:
        if not src_vals:
            continue
        missing_in_slot = [v for v in src_vals if v not in tr_vals and v not in tr_all_set]
        extra_in_slot = [v for v in tr_vals if v not in src_vals]

        if missing_in_slot and extra_in_slot and len(missing_in_slot) == 1 and len(extra_in_slot) == 1:
            correct_val = missing_in_slot[0]
            wrong_val = extra_in_slot[0]
            updated, did_fix = _replace_single_slot_number(out_text, ku_slot_pat, wrong_val, correct_val)
            if did_fix:
                out_text = updated
                tr_all_set.add(correct_val)
                corrections.append(f"{slot_name}:{wrong_val}->{correct_val}")
                warnings.append(f"{slot_name}_mismatch_corrected(src={correct_val},tr={wrong_val})")
                logger.warning(
                    "[NUMBER GUARD] Auto-corrected unambiguous %s mismatch (%s -> %s)%s",
                    slot_name,
                    wrong_val,
                    correct_val,
                    f" [{context_label[:60]}]" if context_label else "",
                )
                continue

        if missing_in_slot:
            warnings.append(
                f"{slot_name}_missing(src={','.join(missing_in_slot)},tr={','.join(tr_vals) or 'none'})"
            )
            logger.warning(
                "[NUMBER GUARD] %s discrepancy: source=%s missing from Sorani translation (found=%s)%s",
                slot_name,
                ",".join(missing_in_slot),
                ",".join(tr_vals) or "none",
                f" [{context_label[:60]}]" if context_label else "",
            )

    # Check other significant numeric figures (e.g. "164 drones" -> dropped or changed)
    src_other_missing = [
        v for v in src_nums.all_significant
        if v not in tr_all_set
        and v not in src_nums.percentages
        and v not in src_nums.currencies
        and v not in src_nums.casualties
    ]
    if src_other_missing:
        # Warn for major numeric discrepancies (counts >= 2 digits or >= 10)
        major_missing = [v for v in src_other_missing if (v.replace(".", "").isdigit() and float(v) >= 10) or "." in v]
        if major_missing:
            warnings.append(f"major_number_missing(src={','.join(major_missing[:5])})")
            logger.warning(
                "[NUMBER GUARD] Major numeric discrepancy: source figures %s absent from Sorani translation%s",
                ",".join(major_missing[:5]),
                f" [{context_label[:60]}]" if context_label else "",
            )

    return NumberGuardResult(text=out_text, warnings=warnings, corrections=corrections)


def lint_sorani_text(
    text: str,
    *,
    is_headline: bool = False,
    source_text: str = "",
) -> tuple[str, list[str]]:
    """Apply deterministic character normalization, domain/CTA stripping, literal AI-slip repairs, and bulletproof neutrality shield."""
    if not text:
        return "", []
    from processing.neutrality_sanitizer import strip_channel_cta_lines

    step0 = strip_channel_cta_lines(text)
    fixes: list[str] = ["channel_cta_stripped"] if step0 != text.strip() else []
    step_dom, dom_stripped = strip_raw_source_domains(step0)
    if dom_stripped:
        fixes.append("raw_source_domain_stripped")
    if is_headline:
        step_dom, sym_stripped = strip_stray_leading_symbols(step_dom)
        if sym_stripped:
            fixes.append("stray_leading_symbol_stripped")
    step1, fixes1 = normalize_stray_arabic_chars(step_dom)
    step2, fixes2 = fix_literal_ai_slips(step1)
    step2b, dup_fixed = clean_duplicate_consecutive_words(step2)
    if dup_fixed:
        fixes.append("duplicate_consecutive_word_cleaned")
    step3, neut_fixes = neutralize_all_partisan_variants(step2b, source_text=source_text)
    step4 = strip_channel_cta_lines(step3)
    if is_headline:
        step4, sym2 = strip_stray_leading_symbols(step4)
        if sym2 and "stray_leading_symbol_stripped" not in fixes:
            fixes.append("stray_leading_symbol_stripped")
    fixes.extend(fixes1 + fixes2 + neut_fixes)
    if step3 != step2b and "neutrality_epithet_sanitized" not in fixes:
        fixes.append("neutrality_epithet_sanitized")
    if step4 != step3 and "channel_cta_stripped" not in fixes:
        fixes.append("channel_cta_stripped")
    return step4, _dedupe_preserve_order(fixes)


def lint_sorani_article(
    translated_title: str,
    translated_summary: str = "",
    *,
    source_title: str = "",
    source_summary: str = "",
    enable_number_guard: bool = True,
) -> SoraniLintResult:
    """
    Run the complete deterministic Sorani Editorial Linter + Entity Grounding +
    Untranslated Persian/Arabic Gate + Final Neutrality Guard + Number Guard on an article's
    translated title and summary.
    """
    raw_t_leak, raw_t_markers = detect_untranslated_persian_arabic(translated_title or "")
    raw_s_leak, raw_s_markers = detect_untranslated_persian_arabic(translated_summary or "")
    combined_src = " ".join(p for p in (source_title, source_summary) if p).strip()

    clean_title, title_fixes = lint_sorani_text(
        translated_title or "", is_headline=True, source_text=combined_src
    )
    clean_summary, summary_fixes = lint_sorani_text(
        translated_summary or "", is_headline=False, source_text=combined_src
    )
    all_fixes = _dedupe_preserve_order(title_fixes + summary_fixes)

    # Repair headline truncated on a dangling preposition from first complete summary sentence when possible
    clean_title, healed_dangling = repair_dangling_headline(clean_title, clean_summary)
    if healed_dangling:
        all_fixes.append("dangling_headline_repaired_from_summary")

    if combined_src and clean_title:
        clean_title, stripped_countries = strip_hallucinated_headline_countries(
            clean_title,
            source_text=combined_src,
            translated_summary=clean_summary,
        )
        for c_key in stripped_countries:
            all_fixes.append(f"hallucinated_country_stripped:{c_key}")
            logger.warning(
                "[ENTITY GUARD] Stripped hallucinated country '%s' from headline (absent from source & summary): '%s'",
                c_key,
                clean_title[:80],
            )

    post_t_leak, post_t_markers = detect_untranslated_persian_arabic(clean_title)
    post_s_leak, post_s_markers = detect_untranslated_persian_arabic(clean_summary)
    has_leakage = bool(raw_t_leak or raw_s_leak or post_t_leak or post_s_leak)
    leak_markers = _dedupe_preserve_order(
        raw_t_markers + raw_s_markers + post_t_markers + post_s_markers
    )
    has_partisan, partisan_terms = check_final_neutrality_guard(clean_title, clean_summary)
    has_foreign_leak, foreign_tokens = check_foreign_token_leak(clean_title, clean_summary)

    warnings: list[str] = []
    corrections: list[str] = []

    if enable_number_guard and combined_src:
        context_lbl = (source_title or clean_title)[:60]
        # Run on summary first (where most casualty/count figures appear), checking full combined translation
        if clean_title and source_title:
            title_ng = run_number_guard(source_title, clean_title, context_label=f"title:{context_lbl}")
            clean_title = title_ng.text
            corrections.extend(title_ng.corrections)
            # Only keep warnings for numbers missing from BOTH title and summary
            sum_raw = _HTML_TAG_RE.sub(" ", clean_summary or "").translate(_TO_ASCII_DIGITS)
            for w in title_ng.warnings:
                if "corrected" in w:
                    warnings.append(w)
                elif not any(tok in sum_raw for tok in re.findall(r"\d[\d,\.]*", w)):
                    warnings.append(w)
        if clean_summary:
            sum_ng = run_number_guard(combined_src, clean_summary, context_label=f"summary:{context_lbl}")
            clean_summary = sum_ng.text
            corrections.extend(sum_ng.corrections)
            title_raw = _HTML_TAG_RE.sub(" ", clean_title or "").translate(_TO_ASCII_DIGITS)
            for w in sum_ng.warnings:
                if "corrected" in w:
                    warnings.append(w)
                elif not any(tok in title_raw for tok in re.findall(r"\d[\d,\.]*", w)):
                    warnings.append(w)

    if all_fixes:
        logger.debug("Sorani linter applied fixes: %s", ",".join(all_fixes))

        if clean_title:
            clean_title = normalize_numerals_to_ascii(clean_title)
        if clean_summary:
            clean_summary = normalize_numerals_to_ascii(clean_summary)

    return SoraniLintResult(
        title=clean_title,
        summary=clean_summary,
        fixes_applied=_dedupe_preserve_order(all_fixes),
        number_warnings=_dedupe_preserve_order(warnings),
        number_corrections=_dedupe_preserve_order(corrections),
        has_untranslated_leakage=has_leakage,
        untranslated_markers=leak_markers,
        has_partisan_leakage=has_partisan,
        partisan_terms=partisan_terms,
        has_foreign_token_leak=has_foreign_leak,
        foreign_leak_tokens=foreign_tokens,
    )
