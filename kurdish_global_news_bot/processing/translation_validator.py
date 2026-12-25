"""
Kurdish Global News Bot — Post-Translation Sorani Quality Validator

Performs strict post-translation validation on Central Kurdish (Sorani) outputs:
  - Rejects empty or truncated headlines/summaries
  - Rejects corrupted placeholders, template tokens, raw JSON, and LLM refusal chatter
  - Rejects excessive untranslated Latin text or multi-word English leakage
  - Rejects wrong non-Arabic/non-Kurdish scripts (Cyrillic, CJK, Greek, Devanagari, etc.)
  - Rejects Arabic/Persian leakage via strict Sorani orthography & stopword verification
  - Verifies URLs in output are not corrupted
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Optional

_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

# Corrupted placeholders, prompt-leakage tokens, or template artifacts
_PLACEHOLDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("corrupted_placeholder", re.compile(r"\{\{[^{}]*\}\}")),
    ("corrupted_placeholder", re.compile(r"\{(?:title|summary|text|headline|body|source|url|date|content)\}", re.IGNORECASE)),
    ("corrupted_placeholder", re.compile(r"__(?:PLACEHOLDER|TITLE|SUMMARY|TEXT|URL|TERM)[A-Z0-9_]*__")),
    ("corrupted_placeholder", re.compile(r"\[(?:INSERT|TODO|TBD|REDACTED|TRANSLAT(?:E|ION)\s+HERE|MISSING)[^\]]*\]", re.IGNORECASE)),
    ("prompt_leakage", re.compile(r"</?untrusted_article_data>", re.IGNORECASE)),
    ("markdown_fence_leak", re.compile(r"```")),
    ("raw_json_leak", re.compile(r'^\s*\{\s*"(?:title|summary|text)"\s*:', re.IGNORECASE)),
    ("sentinel_leak", re.compile(r"[\uE000\uE001]")),
)

# LLM meta-commentary or refusal phrases that must never reach Telegram
_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:as an ai|i cannot translate|i'm unable to translate|here is the translation|translation in kurdish)\b", re.IGNORECASE),
    re.compile(r"(?:بەداخەوە\s+ناتوانم|وەرگێڕانی\s+کوردی\s*:)"),
)

# Disallowed foreign scripts that never belong in Sorani news copy
_WRONG_SCRIPT_RE = re.compile(
    r"["
    r"\u0400-\u04FF"  # Cyrillic
    r"\u0370-\u03FF"  # Greek
    r"\u0590-\u05FF"  # Hebrew
    r"\u0900-\u097F"  # Devanagari
    r"\u3040-\u30FF"  # Hiragana / Katakana
    r"\u4E00-\u9FFF"  # CJK Unified Ideographs
    r"\uAC00-\uD7AF"  # Hangul
    r"]"
)

# Three or more consecutive multi-letter Latin words indicate an untranslated English phrase
_UNTRANSLATED_LATIN_PHRASE_RE = re.compile(r"\b[A-Za-z]{2,}(?:\s+[A-Za-z]{2,}){2,}\b")

# Corrupted URL pattern (e.g., spaces injected inside scheme or before host)
_CORRUPTED_URL_RE = re.compile(
    r"https?(?:\s+:\s*/\s*/|:\s+/\s*/|:/\s+/|://\s+)[^\s]+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TranslationValidationResult:
    """Structured result of post-translation Sorani quality checks."""

    is_valid: bool
    reasons: tuple[str, ...] = ()

    @property
    def summary(self) -> str:
        return ", ".join(self.reasons) if self.reasons else "ok"


def validate_sorani_translation(
    translated: str,
    original: str = "",
    *,
    is_headline: bool = False,
    min_kurdish_ratio: float = 0.72,
    preserve_urls: bool = False,
) -> TranslationValidationResult:
    """
    Validate a translated Sorani Kurdish headline, summary, or text snippet.
    Returns `TranslationValidationResult(is_valid, reasons)`.
    """
    from processing.sorani_linter import (
        check_final_neutrality_guard,
        detect_untranslated_persian_arabic,
        has_dangling_headline_preposition,
    )
    from processing.translator import is_valid_kurdish_sorani

    reasons: list[str] = []
    text = (translated or "").strip()

    if not text:
        return TranslationValidationResult(False, ("empty_output",))

    min_len = 5 if is_headline else 8
    if len(text) < min_len:
        reasons.append("output_too_short")

    if is_headline and "\n" in text:
        reasons.append("multiline_headline")

    if is_headline and re.match(r"^\s*شکاندن\s*(?:\||:|[-–—])", text):
        reasons.append("literal_breaking_calque")

    if is_headline and has_dangling_headline_preposition(text):
        reasons.append("dangling_preposition_headline")

    if is_headline:
        has_partisan, _ = check_final_neutrality_guard(text)
        if has_partisan:
            reasons.append("unattributed_partisan_headline")

    # 1. Placeholders, template leaks, raw JSON, markdown fences
    for reason_code, pattern in _PLACEHOLDER_PATTERNS:
        if pattern.search(text):
            if reason_code not in reasons:
                reasons.append(reason_code)

    # 2. LLM refusal / meta-commentary leakage
    for pattern in _REFUSAL_PATTERNS:
        if pattern.search(text):
            reasons.append("llm_refusal_or_meta_text")
            break

    # 3. Corrupted URLs
    if _CORRUPTED_URL_RE.search(text):
        reasons.append("corrupted_url")

    # Optional strict URL preservation check for standalone snippet translations
    if preserve_urls and original:
        orig_urls = _URL_RE.findall(original)
        for url in orig_urls:
            clean_url = url.rstrip(".,;:!?)")
            if clean_url and clean_url not in text:
                reasons.append("missing_source_url")
                break

    # Strip valid URLs and HTML tags before measuring script ratios
    stripped = _URL_RE.sub(" ", text)
    stripped = _HTML_TAG_RE.sub(" ", stripped).strip()

    # 4. Wrong script check (Cyrillic, CJK, Greek, Hebrew, Devanagari, Hangul)
    if _WRONG_SCRIPT_RE.search(stripped):
        reasons.append("wrong_script")

    # 5. Excessive untranslated Latin text or multi-word English clause leakage
    arabic_script_chars = re.findall(r"[\u0600-\u06FF]", stripped)
    latin_chars = re.findall(r"[A-Za-z]", stripped)
    total_alpha = len(arabic_script_chars) + len(latin_chars)

    if total_alpha == 0 or len(arabic_script_chars) < 3:
        reasons.append("insufficient_kurdish_script")
    else:
        kurdish_ratio = len(arabic_script_chars) / total_alpha
        if kurdish_ratio < min_kurdish_ratio:
            reasons.append("excessive_untranslated_latin")
        if _UNTRANSLATED_LATIN_PHRASE_RE.search(stripped):
            reasons.append("untranslated_latin_phrase")

    # 6. Strict Central Kurdish (Sorani) gate & Untranslated Persian/Arabic leakage gate
    has_fa_ar_leak, _ = detect_untranslated_persian_arabic(text)
    if has_fa_ar_leak:
        reasons.append("untranslated_persian_or_arabic_leakage")
    if "insufficient_kurdish_script" not in reasons and not is_valid_kurdish_sorani(text):
        reasons.append("failed_sorani_script_or_language_gate")

    return TranslationValidationResult(is_valid=len(reasons) == 0, reasons=tuple(reasons))


def build_stricter_retry_prompt(base_prompt: str, failure_reasons: tuple[str, ...]) -> str:
    """Build a stricter corrective system prompt for the single validation-failure retry."""
    reason_text = ", ".join(failure_reasons) if failure_reasons else "sorani_quality_check_failed"
    return (
        f"{base_prompt}\n\n"
        "STRICT RETRY CORRECTION (PREVIOUS OUTPUT WAS REJECTED):\n"
        f"- Rejection reasons: {reason_text}\n"
        "- Rewrite the output completely in pure, formal newsroom Central Kurdish (Sorani).\n"
        "- Use proper Sorani characters (ڕ، ڵ، ۆ، ێ، ە، ک، ی) and RTL punctuation (، and ؟).\n"
        "- Translate ALL English/Arabic/Persian clauses completely — leave ZERO untranslated Latin phrases, "
        "ZERO Arabic/Persian sentences, ZERO placeholders, ZERO markdown fences, and ZERO commentary.\n"
        "- Preserve proper nouns, exact numbers, dates, and any URLs accurately.\n"
        "- Return ONLY the valid JSON object."
    )
