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
        "kushtar_lebakawet_to_kuzhraw",
        re.compile(rf"{_BOUNDARY_LEFT}کوشتاری\s+لێکەوتووەتەوە{_BOUNDARY_RIGHT}"),
        "کوژراوی لێکەوتووەتەوە",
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


def normalize_stray_arabic_chars(text: str) -> tuple[str, list[str]]:
    """
    Normalize stray Arabic letters in Sorani copy while preserving URLs:
      - `ي` / `ى` -> `ی`
      - `ك` -> `ک`
      - `ة` -> `ە`
      - Trailing Arabic `ه` (U+0647) on known Sorani nouns/countries -> `ە` (U+06D5)
    """
    if not text:
        return "", []
    fixes: list[str] = []
    protected, urls = _protect_urls(text)
    out = protected

    if "ي" in out or "ى" in out:
        out = out.replace("ي", "ی").replace("ى", "ی")
        fixes.append("arabic_ya_to_sorani_ya")
    if "ك" in out:
        out = out.replace("ك", "ک")
        fixes.append("arabic_kaf_to_sorani_kaf")
    if "ة" in out:
        out = out.replace("ة", "ە")
        fixes.append("arabic_taa_marbuta_to_sorani_ae")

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


def lint_sorani_text(text: str) -> tuple[str, list[str]]:
    """Apply deterministic character normalization, CTA stripping, literal AI-slip repairs, and neutrality safety net."""
    if not text:
        return "", []
    from processing.neutrality_sanitizer import (
        apply_universal_sorani_neutralizer,
        strip_channel_cta_lines,
    )

    step0 = strip_channel_cta_lines(text)
    fixes: list[str] = ["channel_cta_stripped"] if step0 != text.strip() else []
    step1, fixes1 = normalize_stray_arabic_chars(step0)
    step2, fixes2 = fix_literal_ai_slips(step1)
    step3 = apply_universal_sorani_neutralizer(step2)
    step4 = strip_channel_cta_lines(step3)
    fixes.extend(fixes1 + fixes2)
    if step3 != step2:
        fixes.append("neutrality_epithet_sanitized")
    if step4 != step3 and "channel_cta_stripped" not in fixes:
        fixes.append("channel_cta_stripped")
    return step4, fixes


def lint_sorani_article(
    translated_title: str,
    translated_summary: str = "",
    *,
    source_title: str = "",
    source_summary: str = "",
    enable_number_guard: bool = True,
) -> SoraniLintResult:
    """
    Run the complete deterministic Sorani Editorial Linter + Number Guard on an article's
    translated title and summary prior to publishing.
    """
    clean_title, title_fixes = lint_sorani_text(translated_title or "")
    clean_summary, summary_fixes = lint_sorani_text(translated_summary or "")
    all_fixes = _dedupe_preserve_order(title_fixes + summary_fixes)

    warnings: list[str] = []
    corrections: list[str] = []

    if enable_number_guard and (source_title or source_summary):
        combined_src = " ".join(p for p in (source_title, source_summary) if p)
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

    return SoraniLintResult(
        title=clean_title,
        summary=clean_summary,
        fixes_applied=all_fixes,
        number_warnings=_dedupe_preserve_order(warnings),
        number_corrections=_dedupe_preserve_order(corrections),
    )
