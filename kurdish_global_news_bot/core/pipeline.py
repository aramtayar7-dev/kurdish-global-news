"""
Kurdish Global News Bot — Article Processing Pipeline

Processes articles through validation, importance scoring, duplicate detection,
translation, and formatting — then immediately publishes eligible stories.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
import logging
from pathlib import Path
import re
import time
from typing import Optional
import uuid

from datetime import datetime, timezone
from urllib.parse import urlparse
import httpx
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter, TelegramError, TimedOut
import config
from storage.database import Database
from storage.supabase_db import SupabaseDatabase
from storage.models import Article, Event, PublishedEvent
from storage.translation_cache import SQLiteTranslationCache
from storage.utils import (
    normalize_event_entities,
    normalize_event_key,
    pack_event_metadata,
)
from core.importance_ranker import (
    ImportanceRanker,
    RelevanceEvaluation,
    article_selection_sort_key,
    check_blocked_topic,
    check_pre_filter_off_topic,
    classify_geographic_region,
    classify_priority_tier,
    has_explicit_breaking_marker,
    is_bashur_article,
    is_genuine_kurdistan_event,
    is_politics_or_war,
    select_top_candidates_for_gemini,
)
from core.balancer import QuotaBalancer
from core.duplicate_detector import DuplicateDetector
from core.crisis_tracker import CrisisTracker
from core.source_verifier import (
    TIER_3,
    apply_rumor_shield_prefix,
    apply_verification_guard,
    compute_corroboration,
    get_source_tier,
    is_official_media_source,
    needs_rumor_shield,
)
from processing.deduplicator import (
    OUTCOME_DUPLICATE,
    OUTCOME_NEW_STORY,
    OUTCOME_THREAD_UPDATE,
    SemanticDeduplicator,
)
from processing.extractor import ArticleExtractor
from processing.validator import ArticleValidator
from processing.translator import (
    TranslationEngine,
    TranslationError,
    check_valid_sorani_output,
    is_native_sorani_article,
    is_valid_kurdish_sorani,
    is_valid_sorani_output,
    normalize_sorani_chars,
    normalize_sorani_orthography,
    protect_pre_translation_terms,
    strip_news_dateline,
    strip_pre_translation_prefixes,
    trim_at_sentence_boundary,
)
from processing.content_formatter import (
    ContentFormatter,
    normalize_neutral_terminology,
    prepend_tier3_attribution,
    sanitize_neutral_sorani_text,
    strip_rss_boilerplate,
)
from processing.live_event_updater import LivePostUpdater, extract_source_domain
from processing.media_dedup import (
    check_duplicate_media,
    is_duplicate_media,
    record_published_media,
)
from processing.sorani_linter import (
    check_final_neutrality_guard,
    check_foreign_token_leak,
    has_dangling_headline_preposition,
    lint_sorani_article,
)
from tg_bot.publisher import TelegramPublisher
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics, Timer
import config
from config import (
    ArticleStatus, Priority, MAX_RETRIES, AUTO_PUBLISH,
    MAX_CONCURRENT_ARTICLES, PRIMARY_CATEGORIES,
    PRIMARY_CATEGORY_RATIO, SECONDARY_CATEGORY_RATIO,
    FALLBACK_WINDOW_MINUTES, MAX_ARTICLE_AGE_MINUTES,
    BATCH_PUBLISH_LIMIT, GEMINI_RANK_BATCH_SIZE, MAX_GEMINI_CANDIDATES_PER_CYCLE,
    DEDUP_HISTORY_HOURS,
    is_primary_category,
)

logger = logging.getLogger("core.pipeline")


def _is_telegram_channel_url(url: str) -> bool:
    """Return True for public Telegram post links so watermarked preview screenshots are never scraped."""
    try:
        host = (urlparse((url or "").strip()).netloc or "").lower()
    except Exception:
        return False
    if host.startswith("www."):
        host = host[4:]
    return host in {"t.me", "telegram.me", "telegram.dog"}


def _is_verified_telegram_dispatch(url: str) -> bool:
    """Return True when URL is a canonical post from a configured verified Telegram channel."""
    if not _is_telegram_channel_url(url):
        return False
    try:
        parsed = urlparse((url or "").strip())
        domain_no_port = (parsed.netloc or "").split(":")[0].lower().removeprefix("www.")
        return ArticleValidator._is_configured_telegram_post_url(domain_no_port, parsed.path or "")
    except Exception:
        return False


def _is_transient_quota_or_sorani_error(err_msg: str) -> bool:
    """Return True when translation failed due to API 429/quota exhaustion or temporary timeout."""
    lower = (err_msg or "").lower()
    return any(
        tok in lower
        for tok in ("429", "quota", "cooldown", "exhausted", "rate limit", "timed out", "timeout")
    )


_URGENT_DROUGHT_RESCUE_RE = re.compile(
    r"(?i)(?:\b(?:airstrikes?|missiles?|drones?|explosions?|blast|ceasefire|assassination|"
    r"killed|attack(?:s|ed|ing)?|strikes?|urgent|breaking)\b|"
    r"هێرش|مووشەک|درۆن|تەقینەوە|ئاگربەست|کوژراو|تیرۆر|بەپەلە|"
    r"قصف|غار[ةه]|صاروخ|مسير[ةه]|انفجار|وقف\s+إطلاق\s+النار|مقتل|اغتيال|عاجل)"
)


def is_high_priority_or_keyword_urgent(article: Article) -> bool:
    """
    Return True when an article should seamlessly fall back to OpenRouter / Google Translate
    during Gemini 429 exhaustion rather than stalling into a multi-hour PUBLISH_DROUGHT.
    """
    try:
        score = float(getattr(article, "importance_score", 0.0) or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    if score >= 8.0 or bool(getattr(article, "is_breaking", False)):
        return True
    text = f"{getattr(article, 'original_title', '') or ''} {getattr(article, 'original_summary', '') or ''}"
    return bool(_URGENT_DROUGHT_RESCUE_RE.search(text))


class ArticlePipeline:
    """
    Processes each article independently through the full pipeline:
    Validate → Score → Dedup → Translate → Publish (immediately).

    Each article is processed and published independently.
    No batching. No hourly schedule. No cooldowns.
    """

    def __init__(
        self,
        db: Database,
        publisher: TelegramPublisher,
        health: HealthMonitor,
        metrics: Metrics,
        worker_owner_token: Optional[str] = None,
    ) -> None:
        self._db = db
        self._publisher = publisher
        self._health = health
        self._metrics = metrics
        self._worker_owner_token: str = worker_owner_token or f"worker:{uuid.uuid4()}"
        self._enforce_global_reservation: bool = False
        self._extractor = ArticleExtractor()
        self._validator = ArticleValidator()
        # Share one per-key 429 cooldown map between Gemini ranking and translation
        self._gemini_cooldowns: dict[str, float] = {}
        self._ranker = ImportanceRanker(cooldown_store=self._gemini_cooldowns)
        self._dedup = DuplicateDetector(db)
        self._semantic_dedup = SemanticDeduplicator(db)
        self._quota_balancer = QuotaBalancer(batch_limit=BATCH_PUBLISH_LIMIT)
        translation_cache: Optional[SQLiteTranslationCache] = None
        if getattr(config, "TRANSLATION_CACHE_ENABLED", True):
            raw_db_path = getattr(db, "db_path", None)
            if isinstance(raw_db_path, str) and raw_db_path.strip() and raw_db_path != ":memory:":
                translation_cache = SQLiteTranslationCache(db_path=raw_db_path)
            elif isinstance(db, SupabaseDatabase):
                cfg_cache_path = getattr(config, "TRANSLATION_CACHE_PATH", "") or ""
                if cfg_cache_path and cfg_cache_path != ":memory:":
                    translation_cache = SQLiteTranslationCache(db_path=cfg_cache_path)

        self._translator = TranslationEngine(
            cooldown_store=self._gemini_cooldowns,
            cache=translation_cache,
            allow_google_fallback=False,
        )
        if translation_cache is not None:
            self._translator._owns_cache = True
        self._live_updater = LivePostUpdater()
        self._crisis_tracker = CrisisTracker()
        self._formatter = ContentFormatter()
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENT_ARTICLES)
        self._realtime_publish_lock = asyncio.Lock()
        self._cold_start: Optional[bool] = None
        self._cycle_published_history: Optional[list[dict]] = None
        self._cycle_accepted_refs: list[dict] = []
        self._cycle_corroboration_pool: Optional[list[Article]] = None
        self._diag: dict[str, int] = {
            "translated_count": 0, "published_count": 0,
            "requeued_count": 0, "age_rejected_count": 0,
        }

    def _diag_inc(self, key: str) -> None:
        self._diag[key] = int(self._diag.get(key, 0)) + 1

    def consume_cycle_diagnostics(self) -> dict[str, int]:
        diag = dict(self._diag)
        for k in self._diag:
            self._diag[k] = 0
        return diag

    def set_cold_start(self, enabled: bool) -> None:
        """Set whether cold start protection is active."""
        self._cold_start = enabled

    async def refresh_glossary_from_db(self) -> None:
        """Refresh active Sorani glossary with any custom terms stored in DB."""
        from processing.sorani_glossary import load_glossary_from_db

        merged = await load_glossary_from_db(self._db)
        if hasattr(self._translator, "set_glossary"):
            self._translator.set_glossary(merged)

    def set_cycle_published_history(self, history: Optional[list[dict]]) -> None:
        """Cache the 48-72h persistent published history for the active cycle."""
        self._cycle_published_history = list(history) if history is not None else None
        self._cycle_accepted_refs = []

    def set_cycle_corroboration_pool(self, articles: Optional[list[Article]]) -> None:
        """Cache full pre-dedup candidate articles for zero-API cross-source corroboration."""
        self._cycle_corroboration_pool = list(articles) if articles is not None else None

    async def _get_published_history(self) -> list[dict]:
        """Return cached cycle history or load last 72h published history from storage."""
        if self._cycle_published_history is not None:
            return self._cycle_published_history
        return await self._db.get_recent_published_headlines(hours=DEDUP_HISTORY_HOURS)

    def _record_cycle_published_article(self, article: Article, is_published: bool = True) -> None:
        """Record a prepared or published article into same-cycle dedup state."""
        ev_key = normalize_event_key(getattr(article, "event_key", ""))
        ev_entities = normalize_event_entities(getattr(article, "event_entities", []))
        ref = {
            "id": article.id,
            "source_name": getattr(article, "source_name", "") or "",
            "original_title": article.original_title or "",
            "translated_title": article.translated_title or "",
            "translated_summary": article.translated_summary or "",
            "original_summary": article.original_summary or "",
            "category": article.category or "",
            "published_at": article.published_at or datetime.now(timezone.utc).isoformat(),
            "telegram_message_id": getattr(article, "telegram_message_id", None),
            "thread_root_message_id": getattr(article, "thread_root_message_id", None),
            "is_published": is_published,
            "event_key": ev_key,
            "event_entities": ev_entities,
            "named_entities": article.named_entities or pack_event_metadata(ev_key, ev_entities),
        }
        if article.id is not None:
            self._cycle_accepted_refs = [
                r for r in self._cycle_accepted_refs if r.get("id") != article.id
            ]
        self._cycle_accepted_refs.append(ref)
        if is_published and self._cycle_published_history is not None:
            self._cycle_published_history.insert(0, ref)

    async def _reject_duplicate_event(
        self,
        article: Article,
        matched_id: Optional[int],
        reason: str,
        score: float = 0.0,
        matched_title: str = "",
    ) -> bool:
        """Mark article as REJECTED_DUPLICATE, log cleanly, and record canonical URL in skipped_urls."""
        matched_ref = f"#{matched_id}" if matched_id is not None else "#unknown"
        dedup_reason = reason or "Duplicate event"
        canonical_target = Article.canonicalize_url(article.canonical_url or article.original_url)
        await self._db.update_article_status(
            article.id,
            ArticleStatus.REJECTED_DUPLICATE,
            error_message=f"SKIPPED [Duplicate Event]: matches {matched_ref} ({dedup_reason})",
            importance_score=float(score or article.importance_score or 0.0),
            priority=article.priority,
        )
        await self._db.mark_url_skipped(
            canonical_target,
            title=article.original_title,
            score=float(score or 0.0),
            reason=f"Duplicate Event {matched_ref}: {dedup_reason}"[:500],
        )
        logger.info(
            "SKIPPED [Duplicate Event]: %s — matches %s (%s)",
            article.original_title[:100],
            matched_ref,
            dedup_reason,
        )
        logger.info(
            "Duplicate story blocked: matched '%s' (%s)",
            matched_title or matched_ref,
            dedup_reason,
        )
        self._metrics.increment("articles_semantic_duplicate")
        return False

    async def cleanup(self) -> None:
        """Clean up pipeline resources (ranker, semantic deduplicator, and translator sessions)."""
        await self._ranker.cleanup()
        await self._semantic_dedup.cleanup()
        await self._translator.cleanup()

    def consume_gemini_cycle_stats(self) -> dict[str, int]:
        """Aggregate and reset per-cycle Gemini HTTP 429, quota exhaustion, and OpenRouter rescue counters."""
        r_stats = self._ranker.consume_gemini_cycle_stats()
        t_primary = (
            getattr(self._translator, "gemini_provider", None)
            or getattr(self._translator, "_gemini_provider", None)
            or getattr(self._translator, "_primary", None)
        )
        t_stats = (
            t_primary.consume_gemini_cycle_stats()
            if t_primary is not None and hasattr(t_primary, "consume_gemini_cycle_stats")
            else {"http_429_hits": 0, "quota_exhausted_events": 0, "openrouter_rescued": 0}
        )
        return {
            "http_429_hits": int(r_stats.get("http_429_hits", 0)) + int(t_stats.get("http_429_hits", 0)),
            "quota_exhausted_events": (
                int(r_stats.get("quota_exhausted_events", 0))
                + int(t_stats.get("quota_exhausted_events", 0))
            ),
            "openrouter_rescued": (
                int(r_stats.get("openrouter_rescued", 0))
                + int(t_stats.get("openrouter_rescued", 0))
            ),
            "gemini_calls_cycle": (
                int(r_stats.get("gemini_calls_cycle", 0))
                + int(t_stats.get("gemini_calls_cycle", 0))
            ),
            # Both clients share the same persisted daily counter file.
            "gemini_calls_today": max(
                int(r_stats.get("gemini_calls_today", 0)),
                int(t_stats.get("gemini_calls_today", 0)),
            ),
        }

    async def _check_cold_start(self) -> bool:
        """Check if cold start protection is active."""
        if self._cold_start is None:
            self._cold_start = False
        return self._cold_start

    async def process_article(self, article: Article) -> bool:
        """
        Process a single article through the full pipeline.
        Returns True if the article was successfully published.

        This runs IMMEDIATELY — does not wait for any batch or schedule.
        """
        async with self._semaphore:
            return await self._process_single(article)

    async def process_realtime_article(
        self,
        article: Article,
        *,
        preloaded_history: Optional[list[dict]] = None,
    ) -> bool:
        """
        Low-latency real-time path for live Telethon push & Tier-1 fast-poll items:
          - Uses in-memory `preloaded_history` + `_cycle_accepted_refs` (avoids 5.0s DB stalls).
          - Skips transient VALIDATING/PROCESSING/TRANSLATING DB status writes.
          - Uses single-pass LLM (`evaluate_and_translate_article`, skip_pacing=True) for
            foreign-language posts, cutting LLM round-trips and quota burn in half.
          - Preserves 100% of editorial selectivity (Tier-1 7.5 / Tier-2 8.5), neutrality,
            Sorani linter + Number Guard, Rumor Shield, post-translation dedup, Live Post Edit,
            Crisis Tracker, and Erbil Night Silent Mode rules.
          - Serializes final dedup/publish via `_realtime_publish_lock` so simultaneous posts
            from two channels 1s apart never double-post.
        """
        start_time = time.time()
        article_id = article.id
        rt_history = (
            preloaded_history
            if preloaded_history is not None
            else (self._cycle_published_history if self._cycle_published_history is not None else None)
        )
        if rt_history is None:
            rt_history = await self._get_published_history()

        try:
            # 1. Fast zero-API local pre-screening against in-memory history (no transient DB writes)
            local_ok = await self._local_pre_screen_candidate(
                article,
                use_off_topic_prefilter=False,
                preloaded_history=rt_history,
                skip_transient_status_writes=True,
                skip_db_same_event=True,
                skip_db_dup=True,
            )
            if not local_ok:
                return False

            article_content = strip_rss_boilerplate((article.original_summary or "").strip())[:3000]
            native_sorani = is_native_sorani_article(
                article.original_title,
                article_content,
                source_name=article.source_name,
                source_url=article.original_url,
            )
            used_single_pass = False

            # 2. Single-pass evaluate + translate fast-path for foreign-language Telegram posts
            if (
                not native_sorani
                and hasattr(self._translator, "evaluate_and_translate_article")
            ):
                _age_ref = article.publication_date or getattr(article, "discovered_at", None)
                _young, _age_reason = ArticleValidator.is_recent(_age_ref, max_age_minutes=12)
                if not _young:
                    self._diag_inc("age_rejected_count")
                    logger.info("[EXPIRED] Realtime article %s skipped (age gate): %s", article_id, _age_reason)
                    await self._db.update_article_status(
                        article_id,
                        ArticleStatus.EXPIRED,
                        error_message=f"Age gate pre-translation: {_age_reason}",
                    )
                    article.status = ArticleStatus.EXPIRED
                    return False

                try:
                    with Timer(self._metrics, "translation_time"):
                        single_res = await self._translator.evaluate_and_translate_article(
                            title=article.original_title,
                            summary=article_content,
                            source_name=article.source_name,
                            skip_pacing=True,
                        )
                    threshold = int(getattr(config, "MIN_GLOBAL_RELEVANCE_SCORE", 7))
                    relevance = self._ranker._build_evaluation_from_payload(
                        single_res, article, threshold
                    )
                    eligible = await self._apply_relevance_evaluation(
                        article, relevance, preloaded_history=rt_history
                    )
                    if not eligible:
                        return False

                    tr_title = str(single_res.get("translated_title", "") or "").strip()
                    tr_summary = str(single_res.get("translated_summary", "") or "").strip()
                    if not tr_title or not is_valid_kurdish_sorani(tr_title):
                        raise TranslationError("Single-pass headline missing or invalid Sorani.")
                    if tr_summary and not is_valid_kurdish_sorani(tr_summary):
                        raise TranslationError("Single-pass summary failed strict Sorani gate.")

                    article.translated_title = sanitize_neutral_sorani_text(
                        normalize_neutral_terminology(tr_title)
                    )
                    article.translated_summary = (
                        sanitize_neutral_sorani_text(
                            normalize_neutral_terminology(strip_rss_boilerplate(tr_summary))
                        )
                        if tr_summary
                        else ""
                    )

                    # Deterministic Sorani Editorial Linter, Entity Grounding, Final Neutrality Guard & Untranslated Language Gate
                    lint_res = lint_sorani_article(
                        article.translated_title or "",
                        article.translated_summary or "",
                        source_title=article.original_title or "",
                        source_summary=article_content or article.original_summary or "",
                    )
                    article.translated_title = lint_res.title
                    if article.translated_summary:
                        article.translated_summary = lint_res.summary
                    if lint_res.has_untranslated_leakage:
                        raise TranslationError(
                            f"Single-pass output blocked by untranslated Persian/Arabic gate ({','.join(lint_res.untranslated_markers[:5])})."
                        )
                    if lint_res.has_partisan_leakage:
                        raise TranslationError(
                            f"Single-pass output blocked by final neutrality guard ({','.join(lint_res.partisan_terms[:5])})."
                        )
                    sp_fk_leak, sp_fk_tokens = check_foreign_token_leak(
                        article.translated_title or "",
                        article.translated_summary or "",
                    )
                    if sp_fk_leak:
                        logger.warning(
                            "SKIPPED [Foreign Word Leak] Realtime single-pass article %s (tokens=%s): '%s'",
                            article_id,
                            ",".join(sp_fk_tokens[:6]),
                            (article.original_title or "")[:80],
                        )
                        raise TranslationError(
                            f"SKIPPED [Foreign Word Leak]: {','.join(sp_fk_tokens[:6])}"
                        )
                    if has_dangling_headline_preposition(article.translated_title or ""):
                        raise TranslationError("Single-pass headline truncated on dangling preposition.")
                    article._translation_provider = getattr(self._translator, "last_provider_used", "") or "Gemini"  # type: ignore[attr-defined]

                    # Rumor Shield / Tier-3 verification attribution
                    corrob_count_for_shield = int(getattr(article, "corroborated_source_count", 0) or 0)
                    if getattr(config, "ENABLE_SOURCE_VERIFICATION", True):
                        corrob_obj = getattr(article, "_corroboration_result", None)
                        if corrob_obj is not None:
                            corrob_count_for_shield = max(
                                corrob_count_for_shield,
                                int(getattr(corrob_obj, "corroboration_count", 0) or 0),
                            )
                        if getattr(article, "_is_uncorroborated_tier3", False):
                            if article.translated_summary:
                                article.translated_summary = prepend_tier3_attribution(
                                    article.translated_summary
                                )
                            else:
                                article.translated_summary = "⚠️ هێشتا پشتڕاست نەکراوەتەوە."
                        elif needs_rumor_shield(article, corroboration_count=max(1, corrob_count_for_shield)):
                            if article.translated_summary:
                                article.translated_summary = apply_rumor_shield_prefix(
                                    article.translated_summary
                                )
                            else:
                                article.translated_summary = apply_rumor_shield_prefix(
                                    article.translated_title or ""
                                )

                    sp_valid, sp_reason = check_valid_sorani_output(
                        article.translated_title or "",
                        article.translated_summary or "",
                        article.original_title or "",
                        article_content or article.original_summary or "",
                        source_name=article.source_name,
                        source_url=article.original_url,
                    )
                    if not sp_valid:
                        logger.warning(
                            "SKIPPED [Untranslated Non-Sorani Output] Realtime single-pass article %s (%s): '%s'",
                            article_id,
                            sp_reason,
                            (article.original_title or "")[:80],
                        )
                        raise TranslationError(f"Post-lint single-pass text failed Sorani gate ({sp_reason}).")

                    tr_why = str(single_res.get("why_it_matters", "") or "").strip()
                    if tr_why and float(getattr(article, "importance_score", 0.0) or 0.0) >= float(
                        getattr(config, "WHY_IT_MATTERS_MIN_SCORE", 8.5)
                    ):
                        article.why_it_matters = tr_why

                    used_single_pass = True
                    logger.info(
                        "[REALTIME SINGLE-PASS] Evaluated & translated article %s (score=%s, breaking=%s, %.1fs): '%s'",
                        article_id,
                        article.importance_score,
                        article.is_breaking,
                        time.time() - start_time,
                        article.translated_title[:60],
                    )
                except Exception as sp_exc:
                    article.translated_title = ""
                    article.translated_summary = ""
                    logger.info(
                        "[REALTIME] Single-pass fallback triggered for article %s (%s); using standard path.",
                        article_id,
                        str(sp_exc)[:140],
                    )
                    used_single_pass = False

            if not used_single_pass:
                # Native Sorani bypass or single-pass fallback (preserves drought rescue!)
                if not getattr(article, "_relevance_populated", False):
                    relevance = await self._ranker.evaluate_global_relevance(article)
                    eligible = await self._apply_relevance_evaluation(
                        article, relevance, preloaded_history=rt_history
                    )
                    if not eligible:
                        return False
                prepared = await self.prepare_article_for_publishing(article)
                if not prepared:
                    return False

            # 3. Serialized final post-translation dedup + publish so 2 channels 1s apart never double-post
            async with self._realtime_publish_lock:
                other_refs = [
                    r
                    for r in self._cycle_accepted_refs
                    if (
                        (article_id is not None and r.get("id") != article_id)
                        or (article_id is None and r.get("original_title") != article.original_title)
                    )
                ]
                post_dup = await self._semantic_dedup.check_post_translation_duplicate(
                    article,
                    extra_recent=other_refs,
                    recent_history=rt_history,
                )
                if post_dup.is_duplicate:
                    article.thread_root_message_id = None
                    article.is_thread_update = False
                    return await self._reject_duplicate_event(
                        article,
                        matched_id=post_dup.matched_id,
                        reason=post_dup.reason,
                        score=float(article.importance_score),
                        matched_title=post_dup.matched_title,
                    )
                if post_dup.classification == OUTCOME_THREAD_UPDATE and post_dup.thread_root_message_id is not None:
                    article.thread_root_message_id = int(post_dup.thread_root_message_id)
                    article.is_thread_update = True
                elif post_dup.classification == OUTCOME_NEW_STORY:
                    article.thread_root_message_id = None
                    article.is_thread_update = False

                if used_single_pass:
                    update_fields: dict[str, object] = {
                        "translated_title": article.translated_title,
                        "translated_summary": article.translated_summary,
                        "original_summary": article.original_summary,
                        "category": article.category,
                        "image_url": article.image_url,
                        "importance_score": article.importance_score,
                        "priority": article.priority,
                        "is_breaking": bool(getattr(article, "is_breaking", False)),
                        "region": article.region,
                        "named_entities": article.named_entities,
                        "event_key": article.event_key,
                        "event_entities": article.event_entities,
                        "thread_root_message_id": article.thread_root_message_id,
                    }
                    if getattr(article, "video_url", None):
                        update_fields["video_url"] = article.video_url
                    await self._db.update_article_status(
                        article_id,
                        ArticleStatus.READY_TO_PUBLISH,
                        **update_fields,
                    )
                    article.status = ArticleStatus.READY_TO_PUBLISH

                self._record_cycle_published_article(article, is_published=False)

                if not AUTO_PUBLISH:
                    logger.info("Realtime article %s ready but AUTO_PUBLISH is off.", article_id)
                    return False

                publish_now, reason = await self.should_publish_now(article)
                if not publish_now:
                    logger.info("[REALTIME BALANCER] Holding article %s: %s", article_id, reason)
                    return False

                published = await self._publish_immediately(article)
                if published:
                    self._record_cycle_published_article(article, is_published=True)
                    # Keep caller's preloaded_history list updated if distinct from _cycle_published_history
                    if (
                        preloaded_history is not None
                        and preloaded_history is not self._cycle_published_history
                        and self._cycle_accepted_refs
                    ):
                        latest_ref = self._cycle_accepted_refs[-1]
                        if not any(r.get("id") == latest_ref.get("id") and latest_ref.get("id") is not None for r in preloaded_history):
                            preloaded_history.insert(0, latest_ref)
                return published
        except Exception as e:
            logger.error("Realtime pipeline error for article %s: %s", article_id, str(e)[:300])
            try:
                await self._db.update_article_status(
                    article_id,
                    ArticleStatus.FAILED,
                    error_message=f"Realtime pipeline error: {str(e)[:500]}",
                )
            except Exception:
                pass
            self._health.record_failure("pipeline", str(e))
            self._metrics.increment("pipeline_errors")
            return False
        finally:
            self._metrics.record_timing("article_pipeline_time", time.time() - start_time)

    async def _reject_blocked_topic(self, article: Article, reason_text: str) -> bool:
        """Mark an article SKIPPED and record its URL hash in skipped_urls."""
        await self._db.update_article_status(
            article.id,
            ArticleStatus.SKIPPED,
            error_message=f"SKIPPED [Blocked Topic]: {reason_text}",
            importance_score=0.0,
            priority=Priority.LOW,
        )
        await self._db.mark_url_skipped(
            article.canonical_url or article.original_url,
            title=article.original_title,
            score=2.0,
            reason=reason_text,
        )
        logger.info(
            "SKIPPED [Blocked Topic]: %s — %s",
            article.original_title[:100],
            reason_text,
        )
        self._metrics.increment("articles_blocked_topic")
        return False

    @staticmethod
    def _preserve_video_from_same_batch_duplicate(
        duplicate_art: Article,
        matched_id: Optional[int],
        matched_title: str,
        same_batch_winners: Optional[list[Article]],
    ) -> Optional[Article]:
        """
        Cross-article media transplantation is intentionally disabled to prevent
        attaching one story's `video_url` or `media_group` onto a different article.
        Each published article must strictly retain only its own original source media.
        """
        return None

    async def _local_pre_screen_candidate(
        self,
        article: Article,
        extra_recent: Optional[list[dict]] = None,
        use_off_topic_prefilter: bool = True,
        same_batch_winners: Optional[list[Article]] = None,
        *,
        preloaded_history: Optional[list[dict]] = None,
        io_timeout: Optional[float] = None,
        skip_transient_status_writes: bool = False,
        skip_db_same_event: bool = False,
        skip_db_dup: bool = False,
    ) -> bool:
        """
        Zero-API local validation, topic pre-filtering, heuristic scoring, and
        cross-source deduplication BEFORE sending any candidate to Gemini.
        """
        article_id = article.id
        eff_timeout = float(
            io_timeout if io_timeout is not None else getattr(config, "PRE_SCREEN_IO_TIMEOUT_SECONDS", 5.0)
        )
        logger.info(
            "[DISCOVERED] Processing article %s: '%s' (source: %s, pub_date: %s)",
            article_id, article.original_title[:80], article.source_name,
            article.publication_date or "N/A",
        )

        # ── Step 1: Validate ──
        if not skip_transient_status_writes:
            await self._db.update_article_status(article_id, ArticleStatus.VALIDATING)
        is_cold = await self._check_cold_start()
        is_valid, rejection_reason = self._validator.validate(article, is_cold_start=is_cold)
        if not is_valid:
            await self._db.update_article_status(
                article_id, ArticleStatus.FAILED,
                error_message=f"Validation failed: {rejection_reason}",
            )
            logger.info("[FILTERED] Article %s rejected (%s): '%s'",
                        article_id, rejection_reason, article.original_title[:80])
            self._metrics.increment("articles_rejected")
            return False

        # ── Deterministic Blocked / Off-Topic Guard (Pre-LLM) ──
        blocked_reason = (
            check_pre_filter_off_topic(article)
            if use_off_topic_prefilter
            else check_blocked_topic(article)
        )
        if blocked_reason:
            return await self._reject_blocked_topic(article, blocked_reason)

        # ── Step 2: Score importance ──
        if not skip_transient_status_writes:
            await self._db.update_article_status(article_id, ArticleStatus.PROCESSING)
        score, priority = self._ranker.score_article(article)
        article.importance_score = score
        article.priority = priority

        credibility = ArticleExtractor.get_source_credibility(article.source_name)
        if not self._ranker.is_eligible(score, credibility, article=article):
            await self._db.update_article_status(
                article_id, ArticleStatus.FAILED,
                error_message=f"Below importance threshold: score={score:.2f}",
                importance_score=score, priority=priority,
            )
            logger.info("[FILTERED] Article %s below threshold (score=%.2f, cred=%.2f): '%s'",
                        article_id, score, credibility, article.original_title[:80])
            self._metrics.increment("articles_below_threshold")
            return False

        # ── Step 3: Duplicate detection (Zero-API local + cross-source, bounded timeout) ──
        if skip_db_dup:
            is_dup, dup_reason = False, ""
        else:
            try:
                is_dup, dup_reason = await asyncio.wait_for(
                    self._dedup.is_duplicate(article), timeout=eff_timeout
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "[TIMEOUT] Duplicate check timed out after %.1fs for article %s; failing open.",
                    eff_timeout, article_id,
                )
                is_dup, dup_reason = False, ""

        if is_dup:
            await self._db.update_article_status(
                article_id, ArticleStatus.REJECTED_DUPLICATE,
                error_message=dup_reason,
                importance_score=score, priority=priority,
            )
            logger.info("[FILTERED] Article %s duplicate (%s): '%s'",
                        article_id, dup_reason, article.original_title[:80])
            self._metrics.increment("articles_duplicate")
            return False

        if preloaded_history is not None:
            recent_history = preloaded_history
        else:
            try:
                recent_history = await asyncio.wait_for(
                    self._get_published_history(), timeout=eff_timeout
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "[TIMEOUT] History lookup timed out after %.1fs for article %s; failing open.",
                    eff_timeout, article_id,
                )
                recent_history = []

        combined_extra = list(extra_recent or []) + list(self._cycle_accepted_refs)
        dedup_res = await self._semantic_dedup.check_duplicate(
            article,
            extra_recent=combined_extra,
            recent_history=recent_history,
            allow_pending_cooldown=True,
        )

        if skip_db_same_event:
            same_event, event_reason = False, ""
        else:
            try:
                same_event, event_reason = await asyncio.wait_for(
                    self._dedup.is_same_event_already_published(article), timeout=eff_timeout
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "[TIMEOUT] Same-event check timed out after %.1fs for article %s; failing open.",
                    eff_timeout, article_id,
                )
                same_event, event_reason = False, ""

        if same_event and dedup_res.classification != OUTCOME_THREAD_UPDATE:
            try:
                is_update = await asyncio.wait_for(
                    self._dedup.is_meaningful_update(article), timeout=eff_timeout
                )
            except asyncio.TimeoutError:
                is_update = True
            if not is_update:
                await self._db.update_article_status(
                    article_id, ArticleStatus.REJECTED_DUPLICATE,
                    error_message=f"Same event: {event_reason}",
                    importance_score=score, priority=priority,
                )
                logger.info("[FILTERED] Article %s same event (%s): '%s'",
                            article_id, event_reason, article.original_title[:80])
                self._metrics.increment("articles_same_event")
                return False
            else:
                logger.info("Article %s is a meaningful update to existing event.", article_id)

        if dedup_res.is_duplicate:
            return await self._reject_duplicate_event(
                article,
                matched_id=dedup_res.matched_id,
                reason=dedup_res.reason,
                score=float(score),
                matched_title=dedup_res.matched_title,
            )

        if dedup_res.classification == OUTCOME_THREAD_UPDATE and dedup_res.thread_root_message_id is not None:
            article.thread_root_message_id = int(dedup_res.thread_root_message_id)
            article.is_thread_update = True
            logger.info(
                "[THREAD_UPDATE] Candidate %s earmarked as reply to root msg_id=%s (%s)",
                article_id,
                article.thread_root_message_id,
                dedup_res.delta_reason or dedup_res.reason,
            )

        return True

    @staticmethod
    def _populate_relevance_fields(article: Article, relevance: RelevanceEvaluation) -> None:
        """Populate score, strict breaking gate, event metadata, and priority from relevance output."""
        if getattr(article, "_relevance_populated", False):
            return
        article.importance_score = float(relevance.score)
        is_kurd_content = is_genuine_kurdistan_event(article)
        effective_category = relevance.category
        if effective_category == "kurdistan" and not is_kurd_content:
            effective_category = "military_conflict" if is_politics_or_war(article) else "politics_world"

        article.category = effective_category

        # Clear any Kurdistan regional label if content is not a verified genuine Kurdistan event
        if not is_kurd_content:
            art_reg = (article.region or "").strip().lower()
            if any(k in art_reg for k in ("kurdistan", "کوردستان", "کردستان", "bashur", "rojava", "bakur", "rojhelat")):
                article.region = ""
        article.is_breaking = bool(relevance.is_breaking and article.importance_score >= 9.0)

        ev_key = normalize_event_key(getattr(relevance, "event_key", ""))
        ev_entities = normalize_event_entities(getattr(relevance, "event_entities", []))
        if ev_key:
            article.event_key = ev_key
        if ev_entities:
            article.event_entities = ev_entities
        if getattr(relevance, "update_type", ""):
            article.update_type = relevance.update_type  # type: ignore[attr-defined]
        if article.event_key or article.event_entities:
            article.named_entities = pack_event_metadata(article.event_key, article.event_entities)

        if article.is_breaking and not relevance.used_fallback:
            article.priority = Priority.CRITICAL
        elif not relevance.used_fallback and article.category == "kurdistan":
            if article.priority in (Priority.CRITICAL, Priority.NORMAL):
                article.priority = Priority.HIGH
        elif not article.is_breaking and article.priority == Priority.CRITICAL and not relevance.used_fallback:
            article.priority = Priority.HIGH
        article._relevance_populated = True  # type: ignore[attr-defined]

    async def _apply_relevance_evaluation(
        self,
        article: Article,
        relevance: RelevanceEvaluation,
        extra_recent: Optional[list[dict]] = None,
        same_batch_winners: Optional[list[Article]] = None,
        *,
        preloaded_history: Optional[list[dict]] = None,
    ) -> bool:
        """Apply Gemini relevance threshold, event_key metadata, verification guard, and blocked-topic check."""
        article_id = article.id

        if not relevance.passed:
            reason_text = relevance.reason or "Below global relevance threshold"
            await self._db.update_article_status(
                article_id, ArticleStatus.SKIPPED,
                error_message=f"SKIPPED [Low Global Relevance {relevance.score}/10]: {reason_text}",
                importance_score=relevance.score / 10.0,
                priority=Priority.LOW,
            )
            await self._db.mark_url_skipped(
                article.canonical_url or article.original_url,
                title=article.original_title,
                score=float(relevance.score),
                reason=reason_text,
            )
            logger.info(
                "SKIPPED [Low Global Relevance %d/10]: %s — %s",
                relevance.score,
                article.original_title[:100],
                reason_text,
            )
            self._metrics.increment("articles_low_global_relevance")
            return False

        self._populate_relevance_fields(article, relevance)

        # Second-layer deterministic blocked topic guard behind Gemini & before scraping
        post_blocked = check_blocked_topic(article)
        if post_blocked:
            return await self._reject_blocked_topic(article, post_blocked)

        # Single-source verification guard (blocks uncorroborated Tier-3/X breaking alerts, ZERO API calls)
        if getattr(config, "ENABLE_SOURCE_VERIFICATION", True) and not getattr(article, "_verification_checked", False):
            recent_hist = (
                preloaded_history
                if preloaded_history is not None
                else await self._get_published_history()
            )
            x_extra = list(getattr(article, "_x_context_corroborations", []) or [])
            combined_hist = list(extra_recent or []) + list(self._cycle_accepted_refs) + recent_hist + x_extra
            pool = list(self._cycle_corroboration_pool or [article])
            corrob = compute_corroboration(article, batch_articles=pool, recent_history=combined_hist)
            apply_verification_guard(article, corrob)

        # Zero-extra-API three-way check (NEW_STORY | THREAD_UPDATE | DUPLICATE) using
        # Gemini's English event_key/event_entities & final score/is_breaking cooldown rules
        if (
            article.event_key
            or article.event_entities
            or article.is_thread_update
            or article.thread_root_message_id is not None
        ):
            recent_history = (
                preloaded_history
                if preloaded_history is not None
                else await self._get_published_history()
            )
            combined_extra = list(extra_recent or []) + list(self._cycle_accepted_refs)
            ev_dup = await self._semantic_dedup.check_event_match(
                article, extra_recent=combined_extra, recent_history=recent_history
            )
            if ev_dup.is_duplicate:
                article.thread_root_message_id = None
                article.is_thread_update = False
                return await self._reject_duplicate_event(
                    article,
                    matched_id=ev_dup.matched_id,
                    reason=ev_dup.reason,
                    score=float(article.importance_score),
                    matched_title=ev_dup.matched_title,
                )
            if ev_dup.classification == OUTCOME_THREAD_UPDATE and ev_dup.thread_root_message_id is not None:
                article.thread_root_message_id = int(ev_dup.thread_root_message_id)
                article.is_thread_update = True
                logger.info(
                    "[THREAD_UPDATE] Post-scoring confirmed reply to root msg_id=%s (%s)",
                    article.thread_root_message_id,
                    ev_dup.delta_reason or ev_dup.reason,
                )
            elif ev_dup.classification == OUTCOME_NEW_STORY and ev_dup.stage in ("thread_window_expired", "country_entity_guard"):
                article.thread_root_message_id = None
                article.is_thread_update = False

        return True

    async def _evaluate_candidate(
        self,
        article: Article,
        extra_recent: Optional[list[dict]] = None,
    ) -> bool:
        """
        Single-article evaluation path: local pre-screening + zero-API cross-source
        dedup + Gemini relevance check.
        """
        local_ok = await self._local_pre_screen_candidate(
            article, extra_recent=extra_recent, use_off_topic_prefilter=False
        )
        if not local_ok:
            return False

        relevance = await self._ranker.evaluate_global_relevance(article)
        return await self._apply_relevance_evaluation(article, relevance)

    async def prepare_article_for_publishing(self, article: Article) -> bool:
        """
        Run full-article scraping, Sorani Kurdish translation, neutrality normalization,
        post-translation dedup/threading checks, and persist READY_TO_PUBLISH state.
        Returns True if the article is ready to publish/queue cleanly.
        """
        article_id = article.id
        _prep_t0 = time.monotonic()
        # Age gate: don't burn translation on items that will expire at
        # 15min before they can publish.
        _age_ref = article.publication_date or getattr(article, "discovered_at", None)
        _young, _age_reason = ArticleValidator.is_recent(_age_ref, max_age_minutes=12)
        if not _young:
            self._diag_inc("age_rejected_count")
            logger.info("[EXPIRED] Article %s skipped pre-translation (age gate): %s", article_id, _age_reason)
            await self._db.update_article_status(article_id, ArticleStatus.EXPIRED, error_message=f"Age gate pre-translation: {_age_reason}")
            article.status = ArticleStatus.EXPIRED
            return False

        # ── Step 5: Extract full article text & og:image, verify depth ──
        # Telegram dispatches already carry full text; scraping t.me adds up
        # to 10s/article for nothing. Skip (fresh <15min must publish fast).
        if _is_telegram_channel_url(article.original_url):
            full_text, og_image = None, None
        else:
            full_text, og_image = await self._extractor.fetch_article_content_and_image(article.original_url)
        if not _is_telegram_channel_url(article.original_url):
            if not article.image_url and og_image:
                article.image_url = og_image

        is_verified_tg = _is_verified_telegram_dispatch(article.original_url)
        has_tg_video = bool(is_verified_tg and getattr(article, "video_url", None))
        if has_tg_video:
            min_detail_len = int(getattr(config, "TELEGRAM_VIDEO_MIN_DETAIL_CHARS", 30))
        elif is_verified_tg:
            min_detail_len = int(getattr(config, "TELEGRAM_MIN_ARTICLE_DETAIL_CHARS", 55))
        else:
            min_detail_len = int(getattr(config, "MIN_ARTICLE_DETAIL_CHARS", 160))
        max_detail_similarity = 101.0 if is_verified_tg else 70.0

        if full_text and len(full_text) >= min_detail_len:
            article_content = strip_rss_boilerplate(full_text)[:3000]
            article.original_summary = article_content
            logger.info(
                "Extracted %d chars of full article text from %s",
                len(article_content),
                article.original_url[:70],
            )
        else:
            fallback = strip_rss_boilerplate((article.original_summary or "").strip())
            insufficient, reason = ArticleExtractor.is_insufficient_detail(
                article.original_title,
                fallback,
                min_len=min_detail_len,
                max_similarity=max_detail_similarity,
            )
            if insufficient:
                await self._db.update_article_status(
                    article_id, ArticleStatus.FAILED,
                    error_message=f"SKIPPED: insufficient article detail ({reason})",
                    importance_score=article.importance_score, priority=article.priority,
                )
                logger.info(
                    "[FILTERED] SKIPPED: insufficient article detail for article %s ('%s'): %s",
                    article_id, article.original_title[:80], reason,
                )
                self._metrics.increment("articles_insufficient_detail")
                return False
            article_content = fallback[:3000]

        # Second-layer pre-publish guard after full-article scrape
        scrape_blocked = check_blocked_topic(article)
        if scrape_blocked:
            return await self._reject_blocked_topic(article, scrape_blocked)

        # ── Step 5b: Bypass LLM/Translation on Native Sorani; Translate Foreign Languages Only ──
        await self._db.update_article_status(article_id, ArticleStatus.TRANSLATING)
        native_sorani = is_native_sorani_article(
            article.original_title,
            article_content,
            source_name=article.source_name,
            source_url=article.original_url,
        )
        try:
            with Timer(self._metrics, "translation_time"):
                if native_sorani:
                    article.translated_title = sanitize_neutral_sorani_text(
                        normalize_sorani_orthography(normalize_sorani_chars(article.original_title))
                    )
                    if article_content.strip():
                        cleaned_native_sum = sanitize_neutral_sorani_text(
                            strip_rss_boilerplate(
                                strip_news_dateline(
                                    normalize_sorani_orthography(normalize_sorani_chars(article_content))
                                )
                            )
                        )
                        article.translated_summary = sanitize_neutral_sorani_text(
                            trim_at_sentence_boundary(cleaned_native_sum, max_len=650)
                        )
                    else:
                        article.translated_summary = ""
                    logger.info(
                        "[NATIVE SORANI] Bypassed Gemini/OpenRouter/Google Translate for article %s (%s): '%s'",
                        article_id,
                        article.source_name,
                        article.translated_title[:60],
                    )
                else:
                    art_score = float(getattr(article, "importance_score", 0.0) or 0.0)
                    if art_score >= float(getattr(config, "WHY_IT_MATTERS_MIN_SCORE", 8.5)):
                        try:
                            article.translated_title, article.translated_summary = (
                                await self._translator.translate_article(
                                    title=article.original_title,
                                    summary=article_content,
                                    importance_score=art_score,
                                    source_name=article.source_name,
                                    source_url=article.original_url,
                                )
                            )
                        except TypeError:
                            try:
                                article.translated_title, article.translated_summary = (
                                    await self._translator.translate_article(
                                        title=article.original_title,
                                        summary=article_content,
                                        importance_score=art_score,
                                    )
                                )
                            except TypeError:
                                article.translated_title, article.translated_summary = (
                                    await self._translator.translate_article(
                                        title=article.original_title,
                                        summary=article_content,
                                    )
                                )
                    else:
                        try:
                            article.translated_title, article.translated_summary = (
                                await self._translator.translate_article(
                                    title=article.original_title,
                                    summary=article_content,
                                    source_name=article.source_name,
                                    source_url=article.original_url,
                                )
                            )
                        except TypeError:
                            article.translated_title, article.translated_summary = (
                                await self._translator.translate_article(
                                    title=article.original_title,
                                    summary=article_content,
                                )
                            )

                    # Hard-ban raw Google Translate from publishing (LLM-only policy: Gemini -> OpenRouter)
                    used_provider = str(getattr(self._translator, "last_provider_used", "") or "")
                    if used_provider == "GoogleTranslate":
                        raise TranslationError(
                            "HTTP 429 LLM-only publish policy: GoogleTranslate output is banned from publishing."
                        )
                    article._translation_provider = used_provider or "LLM"  # type: ignore[attr-defined]

            title_ok = await self._translator.validate_translation(
                article.translated_title, article.original_title, is_headline=True
            )
            if not title_ok or not is_valid_kurdish_sorani(article.translated_title or ""):
                raise TranslationError("Headline failed strict Central Kurdish (Sorani) gate.")
            if (article.translated_summary or "").strip() and not is_valid_kurdish_sorani(article.translated_summary):
                raise TranslationError("Summary failed strict Central Kurdish (Sorani) gate.")

            article.translated_title = sanitize_neutral_sorani_text(
                normalize_neutral_terminology(article.translated_title)
            )
            if article.translated_summary:
                article.translated_summary = sanitize_neutral_sorani_text(
                    normalize_neutral_terminology(strip_rss_boilerplate(article.translated_summary))
                )

            # Deterministic Sorani Editorial Linter, Entity Grounding, Final Neutrality Guard,
            # Foreign Token Leak Check & Untranslated Persian/Arabic Gate (0 API calls)
            lint_res = lint_sorani_article(
                article.translated_title or "",
                article.translated_summary or "",
                source_title=article.original_title or "",
                source_summary=article_content or article.original_summary or "",
            )
            article.translated_title = lint_res.title
            if article.translated_summary:
                article.translated_summary = lint_res.summary

            # Strict post-lint Foreign Token Leak Check: retry clean Sorani translation once if dirty,
            # otherwise abort with SKIPPED [Foreign Word Leak] (never publish raw foreign words).
            fk_leak, fk_tokens = check_foreign_token_leak(
                article.translated_title or "",
                article.translated_summary or "",
            )
            if fk_leak and not native_sorani:
                logger.warning(
                    "[FOREIGN WORD LEAK] Article %s retained foreign tokens (%s) post-lint; retrying clean Sorani translation once.",
                    article_id,
                    ",".join(fk_tokens[:6]),
                )
                try:
                    retry_title, retry_summary = await self._translator.translate_article(
                        title=article.original_title,
                        summary=article_content,
                        source_name=article.source_name,
                        source_url=article.original_url,
                    )
                    retry_lint = lint_sorani_article(
                        sanitize_neutral_sorani_text(normalize_neutral_terminology(retry_title or "")),
                        sanitize_neutral_sorani_text(normalize_neutral_terminology(strip_rss_boilerplate(retry_summary or ""))),
                        source_title=article.original_title or "",
                        source_summary=article_content or article.original_summary or "",
                    )
                    article.translated_title = retry_lint.title
                    article.translated_summary = retry_lint.summary
                    lint_res = retry_lint
                except Exception as retry_exc:
                    logger.warning(
                        "SKIPPED [Foreign Word Leak] Retry failed for article %s: %s",
                        article_id,
                        str(retry_exc)[:160],
                    )
                fk_leak, fk_tokens = check_foreign_token_leak(
                    article.translated_title or "",
                    article.translated_summary or "",
                )
            if fk_leak:
                logger.warning(
                    "SKIPPED [Foreign Word Leak] Article %s blocked after linting (tokens=%s): '%s'",
                    article_id,
                    ",".join(fk_tokens[:6]),
                    (article.original_title or "")[:80],
                )
                raise TranslationError(
                    f"SKIPPED [Foreign Word Leak]: {','.join(fk_tokens[:6])}"
                )

            if lint_res.has_untranslated_leakage:
                raise TranslationError(
                    f"Aborted publish: untranslated Persian/Arabic leakage detected ({','.join(lint_res.untranslated_markers[:5])})."
                )
            if lint_res.has_partisan_leakage:
                raise TranslationError(
                    f"Aborted publish: unattributed partisan term detected ({','.join(lint_res.partisan_terms[:5])})."
                )
            if has_dangling_headline_preposition(article.translated_title or ""):
                raise TranslationError("Aborted publish: headline truncated on dangling preposition.")

            # Uncorroborated Tier-3 attribution & Rumor Shield for single-source OSINT claims
            corrob_count_for_shield = int(getattr(article, "corroborated_source_count", 0) or 0)
            if getattr(config, "ENABLE_SOURCE_VERIFICATION", True):
                if not getattr(article, "_verification_checked", False) and (
                    get_source_tier(article.source_name) == TIER_3
                ):
                    recent_hist = await self._get_published_history()
                    pool = list(self._cycle_corroboration_pool or [article])
                    corrob = compute_corroboration(
                        article,
                        batch_articles=pool,
                        recent_history=recent_hist,
                    )
                    apply_verification_guard(article, corrob)
                    corrob_count_for_shield = max(corrob_count_for_shield, corrob.corroboration_count)
                else:
                    corrob_obj = getattr(article, "_corroboration_result", None)
                    if corrob_obj is not None:
                        corrob_count_for_shield = max(corrob_count_for_shield, int(getattr(corrob_obj, "corroboration_count", 0) or 0))
                if getattr(article, "_is_uncorroborated_tier3", False):
                    if article.translated_summary:
                        article.translated_summary = prepend_tier3_attribution(article.translated_summary)
                    else:
                        article.translated_summary = "⚠️ هێشتا پشتڕاست نەکراوەتەوە."
                elif needs_rumor_shield(article, corroboration_count=max(1, corrob_count_for_shield)):
                    if article.translated_summary:
                        article.translated_summary = apply_rumor_shield_prefix(article.translated_summary)
                    else:
                        article.translated_summary = apply_rumor_shield_prefix(article.translated_title or "")

            # Final Sorani output verification gate after terminology normalization
            out_ok, out_reason = check_valid_sorani_output(
                article.translated_title or "",
                article.translated_summary or "",
                article.original_title or "",
                article_content or article.original_summary or "",
                source_name=article.source_name,
                source_url=article.original_url,
            )
            if not out_ok:
                logger.warning(
                    "SKIPPED [Untranslated Non-Sorani Output] Prepared article %s (%s): '%s'",
                    article_id,
                    out_reason,
                    (article.original_title or "")[:80],
                )
                raise TranslationError(f"Post-normalization text failed strict Sorani gate ({out_reason}).")

            logger.info("[TIMING] prepare+translate article %s: %.1fs", article_id, time.monotonic() - _prep_t0)
            self._diag_inc("translated_count")
            logger.info("[TRANSLATED] Article %s translated: '%s' -> '%s'",
                        article_id, article.original_title[:60], article.translated_title[:60])

            # Merge optional event_key / event_entities / update_type emitted by Gemini translation JSON
            tr_meta = getattr(self._translator, "last_event_metadata", None) or {}
            tr_key = normalize_event_key(tr_meta.get("event_key", ""))
            tr_ents = normalize_event_entities(tr_meta.get("event_entities"))
            if tr_key and not article.event_key:
                article.event_key = tr_key
            if tr_ents and not article.event_entities:
                article.event_entities = tr_ents
            if tr_meta.get("update_type") and not getattr(article, "update_type", ""):
                article.update_type = str(tr_meta["update_type"])  # type: ignore[attr-defined]
            tr_why = str(tr_meta.get("why_it_matters", "") or "").strip()
            if tr_why and float(getattr(article, "importance_score", 0.0) or 0.0) >= float(
                getattr(config, "WHY_IT_MATTERS_MIN_SCORE", 8.5)
            ):
                article.why_it_matters = tr_why
            if article.event_key or article.event_entities:
                article.named_entities = pack_event_metadata(article.event_key, article.event_entities)

        except TranslationError as e:
            err_str = str(e)
            rescued = False
            # LLM-Only Rescue: attempt OpenRouter LLM ONLY (NEVER GoogleTranslate!).
            # If both Gemini and OpenRouter fail or are exhausted, requeue cleanly to RETRY_PENDING.
            if (
                _is_transient_quota_or_sorani_error(err_str)
                and getattr(config, "ENABLE_OPENROUTER_FALLBACK", True)
            ):
                openrouter_fb = getattr(self._translator, "_openrouter_provider", None)
                gem_client_ref = getattr(getattr(self._translator, "_gemini_provider", None), "_client", None)
                already_failed_or = bool(getattr(gem_client_ref, "_last_call_openrouter_failed", False))
                if (
                    openrouter_fb is not None
                    and getattr(openrouter_fb, "has_keys", False)
                    and not already_failed_or
                ):
                    try:
                        or_title, or_summary = await openrouter_fb.translate_article(
                            title=article.original_title or "",
                            summary=article.original_summary or "",
                            is_kurdish=False,
                        )
                        or_lint = lint_sorani_article(
                            sanitize_neutral_sorani_text(or_title or ""),
                            sanitize_neutral_sorani_text(or_summary or ""),
                            source_title=article.original_title or "",
                            source_summary=article.original_summary or "",
                        )
                        or_valid, _ = check_valid_sorani_output(
                            or_lint.title,
                            or_lint.summary,
                            article.original_title or "",
                            article.original_summary or "",
                            source_name=article.source_name,
                            source_url=article.original_url,
                        )
                        if (
                            not or_lint.has_untranslated_leakage
                            and not or_lint.has_partisan_leakage
                            and not has_dangling_headline_preposition(or_lint.title)
                            and or_valid
                        ):
                            article.translated_title = or_lint.title
                            article.translated_summary = or_lint.summary
                            article._translation_provider = "OpenRouter"  # type: ignore[attr-defined]
                            rescued = True
                            logger.info(
                                "[LLM RESCUE] Gemini exhausted; rescued article %s via OpenRouter.",
                                article_id,
                            )
                    except Exception as or_exc:
                        logger.warning(
                            "[LLM RESCUE] OpenRouter rescue failed for article %s: %s",
                            article_id,
                            str(or_exc)[:160],
                        )
            if not rescued:
                article.translated_title = ""
                article.translated_summary = ""
                if _is_transient_quota_or_sorani_error(err_str):
                    self._diag_inc("requeued_count")
                    # Preserve RETRY_PENDING cleanly so rate-limited stories retry next cycle (never skipped/published)
                    await self._db.update_article_status(
                        article_id,
                        ArticleStatus.RETRY_PENDING,
                        error_message=f"Retry pending (quota/translation hold): {err_str[:400]}",
                        translated_title="",
                        translated_summary="",
                    )
                else:
                    retry_count = await self._db.increment_retry(article_id, err_str)
                    if retry_count >= MAX_RETRIES:
                        await self._db.update_article_status(
                            article_id, ArticleStatus.FAILED,
                            error_message=f"Translation failed after {MAX_RETRIES} retries: {e}",
                            translated_title="",
                            translated_summary="",
                        )
                self._health.record_failure("translation", err_str)
                self._metrics.increment("translation_failures")
                logger.warning("Translation aborted/deferred for article %s: %s", article_id, err_str[:200])
                return False

        # ── Step 5c: Post-Translation Sorani Kurdish Deduplication & Threading Safety Gate ──
        recent_history = await self._get_published_history()
        post_dup = await self._semantic_dedup.check_post_translation_duplicate(
            article,
            extra_recent=self._cycle_accepted_refs,
            recent_history=recent_history,
        )
        if post_dup.is_duplicate:
            article.thread_root_message_id = None
            article.is_thread_update = False
            return await self._reject_duplicate_event(
                article,
                matched_id=post_dup.matched_id,
                reason=post_dup.reason,
                score=float(article.importance_score),
                matched_title=post_dup.matched_title,
            )
        if post_dup.classification == OUTCOME_THREAD_UPDATE and post_dup.thread_root_message_id is not None:
            article.thread_root_message_id = int(post_dup.thread_root_message_id)
            article.is_thread_update = True
        elif post_dup.classification == OUTCOME_NEW_STORY:
            article.thread_root_message_id = None
            article.is_thread_update = False

        # ── Step 6: Update article with all computed fields ──
        update_fields: dict[str, object] = {
            "translated_title": article.translated_title,
            "translated_summary": article.translated_summary,
            "original_summary": article.original_summary,
            "category": article.category,
            "image_url": article.image_url,
            "importance_score": article.importance_score,
            "priority": article.priority,
            "is_breaking": bool(getattr(article, "is_breaking", False)),
            "region": article.region,
            "named_entities": article.named_entities,
            "event_key": article.event_key,
            "event_entities": article.event_entities,
            "thread_root_message_id": article.thread_root_message_id,
        }
        if getattr(article, "video_url", None):
            update_fields["video_url"] = article.video_url
        await self._db.update_article_status(
            article_id,
            ArticleStatus.READY_TO_PUBLISH,
            **update_fields,
        )
        article.status = ArticleStatus.READY_TO_PUBLISH
        self._record_cycle_published_article(article, is_published=False)
        return True

    async def _scrape_translate_and_publish(
        self,
        article: Article,
        check_category_balancer: bool = True,
    ) -> bool:
        """Run full-article scraping, translation, DB ready update, and Telegram delivery."""
        article_id = article.id
        prepared = await self.prepare_article_for_publishing(article)
        if not prepared:
            return False

        # ── Step 6b: Publish immediately ──
        if AUTO_PUBLISH:
            if check_category_balancer:
                category_group = "PRIMARY" if is_primary_category(article.category) else "SECONDARY"
                publish_now, reason = await self.should_publish_now(article)
                if publish_now:
                    logger.info("[BALANCER] [%s] Publishing article %s ('%s'): %s",
                                category_group, article_id, article.category, reason)
                    return await self._publish_immediately(article)
                else:
                    logger.info("[BALANCER] [%s] Holding article %s ('%s'): %s",
                                category_group, article_id, article.category, reason)
                    return False
            return await self._publish_immediately(article)
        else:
            logger.info("Article %s ready but AUTO_PUBLISH is off.", article_id)
            return False

    async def _process_single(self, article: Article) -> bool:
        """Full pipeline for a single article."""
        start_time = time.time()
        article_id = article.id

        try:
            eligible = await self._evaluate_candidate(article)
            if not eligible:
                return False
            return await self._scrape_translate_and_publish(article, check_category_balancer=True)

        except Exception as e:
            logger.error("Pipeline error for article %s: %s", article_id, str(e)[:300])
            try:
                await self._db.update_article_status(
                    article_id, ArticleStatus.FAILED,
                    error_message=f"Pipeline error: {str(e)[:500]}",
                )
            except Exception:
                pass
            self._health.record_failure("pipeline", str(e))
            self._metrics.increment("pipeline_errors")
            return False
        finally:
            duration = time.time() - start_time
            self._metrics.record_timing("article_pipeline_time", duration)

    async def should_publish_now(self, article: Article) -> tuple[bool, str]:
        """
        Determine if an article should publish immediately based on the 60/40 balancer:
        1. CRITICAL priority breaking news from ANY category always publishes immediately.
        2. Primary focus articles (war, military, world leaders, geopolitics) always publish immediately.
        3. Secondary focus articles publish immediately if:
           a. Secondary share in the recent 20-article window is <= 40% (or < 5 recent articles exist), OR
           b. Automatic Fallback is active (no primary article published within FALLBACK_WINDOW_MINUTES).
        Returns (should_publish, reason_description).
        """
        # 1. CRITICAL breaking news from ANY category always passes immediately
        if article.priority == Priority.CRITICAL:
            return True, "CRITICAL breaking news bypasses category ratio check"

        # 2. Primary category articles always publish immediately
        if is_primary_category(article.category):
            return True, f"PRIMARY focus category ('{article.category}') publishes immediately"

        # 3. Secondary category articles: check rolling window balance (last 20 published)
        recent_published = await self._db.get_recent_published_articles(limit=20)
        total_recent = len(recent_published)

        # Small sample (< 5 published articles in DB): allow publishing
        if total_recent < 5:
            return True, f"Recent publishing history sample small ({total_recent} < 5 articles); secondary permitted"

        secondary_count = sum(1 for a in recent_published if not is_primary_category(a.category))
        secondary_ratio = secondary_count / total_recent

        if secondary_ratio <= SECONDARY_CATEGORY_RATIO:
            return True, (
                f"Secondary share ({secondary_count}/{total_recent} = {secondary_ratio:.1%}) "
                f"<= target threshold {SECONDARY_CATEGORY_RATIO:.0%}"
            )

        # 4. Secondary share is > 40%: check automatic fallback window
        last_primary_dt = await self._db.get_last_published_primary_time(PRIMARY_CATEGORIES)
        now = datetime.now(timezone.utc)

        if last_primary_dt is None:
            return True, "FALLBACK ACTIVE: No primary news in history; relaxing ratio for secondary news"

        elapsed_minutes = (now - last_primary_dt).total_seconds() / 60.0
        if elapsed_minutes >= FALLBACK_WINDOW_MINUTES:
            return True, (
                f"FALLBACK ACTIVE: No primary news published in the last {elapsed_minutes:.1f}m "
                f"(>= {FALLBACK_WINDOW_MINUTES}m threshold); relaxing ratio for secondary news"
            )

        return False, (
            f"RATIO HELD: Secondary share is {secondary_ratio:.1%} (> {SECONDARY_CATEGORY_RATIO:.0%}) "
            f"and primary news was published {elapsed_minutes:.1f}m ago (< {FALLBACK_WINDOW_MINUTES}m)"
        )

    def _requires_authoritative_global_guard(self, article: Article) -> bool:
        """Return True when publishing a Global article requires an authoritative DB lease."""
        article_region = getattr(article, "region", None) or classify_geographic_region(article)
        article.region = article_region
        if article_region != "global":
            return False
        if isinstance(self._db, SupabaseDatabase):
            return True
        if getattr(article, "_global_reservation_id", None):
            return True
        if getattr(article, "_require_global_reservation", False):
            return True
        return bool(self._enforce_global_reservation)

    async def _release_global_reservation_safe(
        self,
        reservation_id: Optional[str],
        owner_token: str,
        reason: str,
    ) -> None:
        """Best-effort release of a reserved/pre-send Global slot."""
        if not reservation_id or not hasattr(self._db, "release_global_reservation"):
            return
        try:
            await self._db.release_global_reservation(
                reservation_id=reservation_id,
                owner_token=owner_token,
                reason=reason,
            )
        except Exception as exc:
            logger.error(
                "[GLOBAL GUARD] Failed releasing reservation %s (%s): %s",
                reservation_id, reason, str(exc)[:200],
            )

    async def _publish_immediately(self, article: Article) -> bool:
        """Publish and always log a publish_result line (message_id or error_type)."""
        try:
            ok = await self._publish_immediately_inner(article)
        except Exception as exc:
            logger.error(
                "[DIAG] publish_result article_id=%s ok=false message_id=none error_type=%s",
                article.id, type(exc).__name__,
            )
            raise
        if ok:
            self._diag_inc("published_count")
        elif getattr(article, "status", None) in (
            ArticleStatus.RETRY_PENDING, ArticleStatus.QUEUED,
        ):
            self._diag_inc("requeued_count")
        logger.info(
            "[DIAG] publish_result article_id=%s ok=%s message_id=%s error_type=%s status=%s",
            article.id, str(bool(ok)).lower(),
            getattr(article, "telegram_message_id", None) or "none",
            getattr(article, "_publish_error_type", None) or ("none" if ok else "not_published"),
            getattr(getattr(article, "status", None), "value", getattr(article, "status", None)),
        )
        return ok

    async def _publish_immediately_inner(self, article: Article) -> bool:
        """Publish an article to Telegram IMMEDIATELY after final topic & Sorani verification."""
        article_id = article.id
        require_global_guard = self._requires_authoritative_global_guard(article)
        reservation_id: Optional[str] = getattr(article, "_global_reservation_id", None)
        owner_token: str = getattr(article, "_global_owner_token", None) or self._worker_owner_token
        article._global_lifecycle_handled = False
        article._telegram_outcome = "not_sent"

        # Central pause guard: when admin paused automatic publishing via /pause, skip ALL automatic sends
        from tg_bot.admin_control import is_bot_paused

        if await is_bot_paused(self._db):
            logger.info(
                "[PAUSED] Automatic publishing is paused; deferring article %s.",
                article_id,
            )
            if require_global_guard and reservation_id:
                await self._release_global_reservation_safe(reservation_id, owner_token, "bot_paused")
                article._global_lifecycle_handled = True
            return False

        # Freshness gate (user rule): never publish news older than
        # MAX_ARTICLE_AGE_MINUTES (15), however long it sat queued/recovered.
        _pub_ref = article.publication_date or getattr(article, "discovered_at", None)
        _fresh, _fresh_reason = ArticleValidator.is_recent(
            _pub_ref, max_age_minutes=MAX_ARTICLE_AGE_MINUTES
        )
        if not _fresh:
            self._diag_inc("age_rejected_count")
            article._publish_error_type = "age_expired"
            logger.info("[EXPIRED] Article %s too old to publish: %s", article_id, _fresh_reason)
            if require_global_guard and reservation_id:
                await self._release_global_reservation_safe(reservation_id, owner_token, "article_too_old")
                article._global_lifecycle_handled = True
            await self._db.update_article_status(
                article_id, ArticleStatus.EXPIRED,
                error_message=f"Expired before publish: {_fresh_reason}",
            )
            article.status = ArticleStatus.EXPIRED
            return False

        # Never publish blocked topics or non-Sorani/untranslated text (e.g. from older held DB rows)
        blocked_reason = check_blocked_topic(article)
        if blocked_reason:
            if require_global_guard and reservation_id:
                await self._release_global_reservation_safe(reservation_id, owner_token, f"blocked_topic:{blocked_reason}")
                article._global_lifecycle_handled = True
            return await self._reject_blocked_topic(article, blocked_reason)

        # Hard-Ban Raw Google Translate From Publishing (LLM-Only Policy)
        if getattr(article, "_translation_provider", "") == "GoogleTranslate":
            logger.warning(
                "[BLOCKED PUBLISH] Article %s blocked by LLM-only policy (GoogleTranslate output forbidden).",
                article_id,
            )
            if require_global_guard and reservation_id:
                await self._release_global_reservation_safe(reservation_id, owner_token, "google_translate_banned")
                article._global_lifecycle_handled = True
            await self._db.update_article_status(
                article_id,
                ArticleStatus.RETRY_PENDING,
                error_message="Aborted publish: GoogleTranslate banned by LLM-only policy",
                translated_title="",
                translated_summary="",
            )
            return False

        # Mandatory Final Quality & Neutrality Shield right before Telegram send (batch + realtime)
        final_lint = lint_sorani_article(
            article.translated_title or "",
            article.translated_summary or "",
            source_title=article.original_title or "",
            source_summary=article.original_summary or "",
            enable_number_guard=False,
        )
        article.translated_title = final_lint.title
        if article.translated_summary:
            article.translated_summary = final_lint.summary

        headline_partisan, headline_partisan_terms = check_final_neutrality_guard(
            article.translated_title or ""
        )
        final_fk_leak, final_fk_tokens = check_foreign_token_leak(
            article.translated_title or "",
            article.translated_summary or "",
        )
        final_sorani_ok, final_sorani_reason = check_valid_sorani_output(
            article.translated_title or "",
            article.translated_summary or "",
            article.original_title or "",
            article.original_summary or "",
            source_name=article.source_name,
            source_url=article.original_url,
        )

        if (
            final_fk_leak
            or final_lint.has_untranslated_leakage
            or final_lint.has_partisan_leakage
            or headline_partisan
            or has_dangling_headline_preposition(article.translated_title or "")
            or not final_sorani_ok
        ):
            if final_fk_leak:
                logger.warning(
                    "SKIPPED [Foreign Word Leak] Article %s blocked before publish "
                    "(tokens=%s, source=%s, '%s').",
                    article_id,
                    ",".join(final_fk_tokens[:6]),
                    article.source_name,
                    (article.original_title or "")[:80],
                )
            elif not final_sorani_ok or final_lint.has_untranslated_leakage:
                logger.warning(
                    "SKIPPED [Untranslated Non-Sorani Output] Article %s blocked before publish "
                    "(reason=%s, source=%s, '%s'); moving to RETRY_PENDING.",
                    article_id,
                    final_sorani_reason if not final_sorani_ok else ",".join(final_lint.untranslated_markers[:5]),
                    article.source_name,
                    (article.original_title or "")[:80],
                )
            else:
                logger.warning(
                    "[BLOCKED PUBLISH] Article %s failed final Sorani/neutrality/language publish gate "
                    "(partisan=%s, '%s'); moving to RETRY_PENDING.",
                    article_id,
                    ",".join(headline_partisan_terms or final_lint.partisan_terms) or "none",
                    article.original_title[:60],
                )
            article.translated_title = ""
            article.translated_summary = ""
            if require_global_guard and reservation_id:
                await self._release_global_reservation_safe(
                    reservation_id,
                    owner_token,
                    "foreign_word_leak" if final_fk_leak else "sorani_gate_failed",
                )
                article._global_lifecycle_handled = True
            await self._db.update_article_status(
                article_id,
                ArticleStatus.SKIPPED if final_fk_leak else ArticleStatus.RETRY_PENDING,
                error_message=(
                    f"SKIPPED [Foreign Word Leak]: {','.join(final_fk_tokens[:6])}"
                    if final_fk_leak
                    else (
                        f"SKIPPED [Untranslated Non-Sorani Output]: {final_sorani_reason}"
                        if not final_sorani_ok
                        else "Aborted publish: failed final neutrality, Sorani, or headline quality shield"
                    )
                ),
                translated_title="",
                translated_summary="",
            )
            return False

        # Evaluate multi-source Breaking News promotion (>= BREAKING_MIN_SOURCES within window)
        brk_eval = self._live_updater.evaluate_breaking_status(article)
        if len(brk_eval.independent_sources) >= 2:
            article.corroborated_source_count = max(
                int(getattr(article, "corroborated_source_count", 0) or 0),
                len(brk_eval.independent_sources),
            )
        if not getattr(article, "is_breaking", False):
            if brk_eval.is_breaking and brk_eval.reason.startswith("multi_source_corroboration"):
                article.is_breaking = True
                article.priority = getattr(Priority, "URGENT", "URGENT")

        # Attempt in-place Live Post Update if this event_fingerprint was already published recently.
        # Articles carrying a video_url or media_group album (including `is_thread_update` replies) MUST NOT
        # be collapsed into a text/caption-only in-place edit; they publish natively via `send_video` / `send_media_group`.
        has_video_url = bool((getattr(article, "video_url", None) or "").strip())
        has_media_group = len(getattr(article, "media_group", None) or []) >= 2
        if (
            getattr(config, "ENABLE_LIVE_POST_UPDATES", True)
            and hasattr(self._db, "get_published_event")
        ):
            if has_video_url or has_media_group:
                try:
                    if getattr(article, "thread_root_message_id", None) is None:
                        from processing.deduplicator import has_country_mismatch, resolve_article_canonical_event_key

                        fp = article.event_fingerprint or article.compute_event_fingerprint()
                        pe = await self._db.get_published_event(fp)
                        if (
                            (not isinstance(pe, PublishedEvent) or not pe.telegram_message_id)
                            and hasattr(self._db, "get_published_event_by_canonical_key")
                        ):
                            ckey = resolve_article_canonical_event_key(article)
                            if ckey:
                                pe = await self._db.get_published_event_by_canonical_key(ckey)
                        if (
                            isinstance(pe, PublishedEvent)
                            and pe.telegram_message_id
                            and not has_country_mismatch(article, pe)
                        ):
                            article.thread_root_message_id = int(pe.telegram_message_id)
                            article.is_thread_update = True
                    if getattr(article, "is_thread_update", False) or getattr(article, "thread_root_message_id", None):
                        logger.info(
                            "[THREAD_UPDATE VIDEO] Bypassing in-place text edit for article %s to publish native send_video (reply_to=%s).",
                            article_id,
                            getattr(article, "thread_root_message_id", None),
                        )
                except Exception as exc:
                    logger.debug("Video thread-root anchor lookup skipped (%s): %s", article_id, str(exc)[:140])
            else:
                try:
                    live_res = await self._live_updater.try_apply_live_update(
                        article, self._db, self._publisher
                    )
                    if live_res.handled:
                        article.telegram_message_id = live_res.message_id
                        article.published_at = datetime.now(timezone.utc).isoformat()
                        article.status = ArticleStatus.PUBLISHED
                        if article_id is not None:
                            await self._db.update_article_status(
                                article_id,
                                ArticleStatus.PUBLISHED,
                                telegram_message_id=live_res.message_id,
                                is_breaking=bool(article.is_breaking or live_res.promoted_to_breaking),
                            )
                        self._record_cycle_published_article(article, is_published=True)
                        return True
                except Exception as exc:
                    logger.debug("Live post update check skipped (%s): %s", article_id, str(exc)[:140])

        canonical_url = (
            getattr(article, "canonical_url", None)
            or getattr(article, "original_url", None)
            or f"article:{article_id}"
        )
        lease_seconds = int(getattr(config, "GLOBAL_RESERVATION_LEASE_SECONDS", 180) or 180)
        publish_timeout = float(getattr(config, "TELEGRAM_PUBLISH_TIMEOUT_SECONDS", 120.0) or 120.0)
        global_lifecycle_closed = False
        renew_task: Optional[asyncio.Task] = None
        send_started = False
        send_finished = False

        try:
            if require_global_guard:
                if not reservation_id:
                    try:
                        reserve_res = await self._db.reserve_global_slot(
                            canonical_url=canonical_url,
                            owner_token=owner_token,
                            article_id=article_id,
                            batch_id=getattr(article, "_global_batch_id", "") or "",
                            lease_seconds=lease_seconds,
                            url_hash=getattr(article, "url_hash", "") or "",
                        )
                    except Exception as exc:
                        logger.error(
                            "[GLOBAL GUARD] Authoritative reservation failed closed for article %s: %s",
                            article_id, str(exc)[:200],
                        )
                        return False

                    if not isinstance(reserve_res, dict) or not reserve_res.get("admitted"):
                        reason = reserve_res.get("reason", "denied") if isinstance(reserve_res, dict) else "invalid_response"
                        logger.info(
                            "[GLOBAL GUARD] Deferred Global publish for article %s before Telegram send (%s).",
                            article_id, reason,
                        )
                        if article_id is not None and getattr(article, "status", None) != ArticleStatus.QUEUED:
                            with suppress(Exception):
                                await self._db.update_article_status(
                                    article_id,
                                    ArticleStatus.QUEUED,
                                    error_message=f"Deferred Global admission: {reason}",
                                )
                        return False

                    reservation_id = reserve_res.get("reservation_id")
                    owner_token = reserve_res.get("owner_token") or owner_token
                    article._global_reservation_id = reservation_id
                    article._global_owner_token = owner_token

                try:
                    pub_gate = await self._db.mark_global_publishing(
                        reservation_id=reservation_id,
                        owner_token=owner_token,
                        lease_seconds=lease_seconds,
                    )
                except Exception as exc:
                    logger.error(
                        "[GLOBAL GUARD] mark_global_publishing failed closed for article %s: %s",
                        article_id, str(exc)[:200],
                    )
                    await self._release_global_reservation_safe(reservation_id, owner_token, "mark_publishing_error")
                    article._global_lifecycle_handled = True
                    global_lifecycle_closed = True
                    return False

                if not isinstance(pub_gate, dict) or not pub_gate.get("ok") or not pub_gate.get("admitted"):
                    reason = pub_gate.get("reason", "denied") if isinstance(pub_gate, dict) else "invalid_response"
                    state = pub_gate.get("state", "unknown") if isinstance(pub_gate, dict) else "unknown"
                    logger.warning(
                        "[GLOBAL GUARD] Pre-publish Global transition denied for article %s (reason=%s, state=%s).",
                        article_id, reason, state,
                    )
                    if state in ("RESERVED", "RENEWED", "unknown") and reason not in (
                        "reservation_not_found",
                        "already_committed",
                        "owner_mismatch",
                        "ambiguous_publication_locked",
                        "invalid_state",
                    ):
                        await self._release_global_reservation_safe(
                            reservation_id, owner_token, f"prepublish_denied:{reason}"
                        )
                    article._global_lifecycle_handled = True
                    global_lifecycle_closed = True
                    if (
                        article_id is not None
                        and reason not in ("ambiguous_publication_locked", "already_committed")
                        and getattr(article, "status", None) != ArticleStatus.QUEUED
                    ):
                        with suppress(Exception):
                            await self._db.update_article_status(
                                article_id,
                                ArticleStatus.QUEUED,
                                error_message=f"Deferred Global publish: {reason}",
                            )
                    return False

            await self._db.update_article_status(article_id, ArticleStatus.PUBLISHING)

            if require_global_guard and reservation_id and hasattr(self._db, "renew_global_reservation"):
                renew_interval = max(15.0, min(60.0, float(lease_seconds) / 3.0))

                async def _renew_lease_loop() -> None:
                    while True:
                        await asyncio.sleep(renew_interval)
                        try:
                            res = await self._db.renew_global_reservation(
                                reservation_id=reservation_id,
                                owner_token=owner_token,
                                lease_seconds=lease_seconds,
                            )
                            if isinstance(res, dict) and not res.get("ok"):
                                logger.warning(
                                    "[GLOBAL GUARD] Lease renewal halted for %s (%s)",
                                    reservation_id, res.get("reason"),
                                )
                                return
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            logger.warning(
                                "[GLOBAL GUARD] Lease renewal error for %s: %s",
                                reservation_id, str(exc)[:160],
                            )

                renew_task = asyncio.create_task(_renew_lease_loop())

            # Perceptual media deduplication check on pre-prepared local media right before publish
            pre_media_path = (
                getattr(article, "_prepared_branded_video_path", None)
                or getattr(article, "_prepared_media_path", None)
            )
            if pre_media_path and Path(str(pre_media_path)).is_file():
                is_dup_media = await asyncio.to_thread(is_duplicate_media, pre_media_path)
                if is_dup_media:
                    article._duplicate_media_reason = f"matched_24h_dhash:{Path(str(pre_media_path)).name}"  # type: ignore[attr-defined]
                    logger.info(
                        "SKIPPED [Duplicate Video/Image Media] Article %s (%s): '%s'",
                        article_id,
                        article.source_name,
                        article.original_title[:60],
                    )
                    if require_global_guard and reservation_id and not global_lifecycle_closed:
                        await self._release_global_reservation_safe(
                            reservation_id, owner_token, "duplicate_media"
                        )
                        article._global_lifecycle_handled = True
                        global_lifecycle_closed = True
                    await self._db.update_article_status(
                        article_id,
                        ArticleStatus.SKIPPED,
                        error_message=f"SKIPPED [Duplicate Video/Image Media]: {article._duplicate_media_reason}"[:500],
                    )
                    await self._db.mark_url_skipped(
                        article.canonical_url or article.original_url,
                        title=article.original_title,
                        score=float(article.importance_score or 0.0),
                        reason="duplicate_perceptual_media",
                    )
                    self._metrics.increment("articles_duplicate")
                    return False
                _, _, pre_hashes = await asyncio.to_thread(check_duplicate_media, pre_media_path)
                article._pending_media_hashes = pre_hashes  # type: ignore[attr-defined]
                article._media_hashes_checked = True  # type: ignore[attr-defined]

            send_started = True
            with Timer(self._metrics, "publish_time"):
                if require_global_guard:
                    message_id = await asyncio.wait_for(
                        self._publisher.publish_article(article),
                        timeout=publish_timeout,
                    )
                else:
                    message_id = await self._publisher.publish_article(article)
            send_finished = True

            if renew_task is not None:
                renew_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await renew_task
                renew_task = None

            if message_id is not None:
                # Record perceptual media dHash(es) after confirmed Telegram publish
                pending_hashes = getattr(article, "_pending_media_hashes", None) or []
                if pending_hashes and not getattr(article, "_media_hashes_recorded", False):
                    try:
                        await asyncio.to_thread(
                            record_published_media,
                            hashes=list(pending_hashes),
                            kind="video" if has_video_url else "photo",
                            source=article.source_name or "",
                            article_id=article_id,
                        )
                        article._media_hashes_recorded = True  # type: ignore[attr-defined]
                    except Exception as md_exc:
                        logger.debug("Skipping media hash persistence (%s): %s", article_id, str(md_exc)[:120])

                # Success — Telegram confirmed delivery; record message_id & optional thread root anchor
                article.telegram_message_id = message_id
                article.published_at = datetime.now(timezone.utc).isoformat()
                article.status = ArticleStatus.PUBLISHED

                # Record in published_events (SQLite & Supabase) for future Live Post Updates & Breaking promotion
                if hasattr(self._db, "upsert_published_event"):
                    try:
                        from processing.deduplicator import resolve_article_canonical_event_key

                        fp = article.event_fingerprint or article.compute_event_fingerprint()
                        canon_ev_key = resolve_article_canonical_event_key(article)
                        domain = extract_source_domain(article.original_url, article.source_name)
                        default_has_media = bool(
                            getattr(article, "image_url", None)
                            or getattr(article, "video_url", None)
                            or getattr(article, "media_group", None)
                        )
                        has_media = bool(getattr(article, "_last_published_has_media", default_has_media))
                        rendered = str(getattr(article, "_last_published_text", "") or "")
                        if not rendered:
                            rendered = (
                                self._formatter.format_caption(article)
                                if has_media
                                else self._formatter.format_telegram_message(article)
                            )
                        await self._db.upsert_published_event(
                            PublishedEvent(
                                event_fingerprint=fp,
                                telegram_chat_id=str(getattr(self._publisher, "_channel_id", "") or config.TELEGRAM_CHANNEL_ID),
                                telegram_message_id=int(message_id),
                                has_media=has_media,
                                is_breaking=bool(getattr(article, "is_breaking", False)),
                                source_domains=[domain] if domain and domain != "unknown" else [],
                                update_count=0,
                                rendered_text=rendered,
                                published_at=article.published_at,
                                last_updated_at=article.published_at,
                                canonical_event_key=canon_ev_key,
                            )
                        )
                    except Exception as pe_exc:
                        logger.debug("Skipping published_events persistence: %s", pe_exc)

                # Update Auto-Pinned Live Crisis Tracker for breaking country clusters (stored in bot_state JSON)
                if getattr(article, "is_breaking", False) and getattr(config, "ENABLE_CRISIS_TRACKER", True):
                    try:
                        await self._crisis_tracker.record_breaking_post(
                            article, int(message_id), self._db, self._publisher
                        )
                    except Exception as ct_exc:
                        logger.debug("Skipping crisis tracker update (%s): %s", article_id, str(ct_exc)[:140])

                finalized_atomically = False
                if require_global_guard and reservation_id and hasattr(self._db, "finalize_global_publication"):
                    try:
                        fin = await self._db.finalize_global_publication(
                            reservation_id=reservation_id,
                            owner_token=owner_token,
                            article_id=article_id,
                            telegram_message_id=message_id,
                            thread_root_message_id=article.thread_root_message_id,
                            is_breaking=bool(getattr(article, "is_breaking", False)),
                            published_at=article.published_at,
                        )
                        if isinstance(fin, dict) and fin.get("ok"):
                            article.published_at = fin.get("published_at") or article.published_at
                            finalized_atomically = True
                        else:
                            logger.critical(
                                "[GLOBAL GUARD] Telegram confirmed msg_id=%s for article %s but finalize_global_publication failed (%s); falling back to article update to prevent double-send.",
                                message_id, article_id, fin,
                            )
                    except Exception as exc:
                        logger.critical(
                            "[GLOBAL GUARD] Telegram confirmed msg_id=%s for article %s but finalize_global_publication raised %s; falling back to article update.",
                            message_id, article_id, str(exc)[:200],
                        )
                    article._global_lifecycle_handled = True
                    global_lifecycle_closed = True

                if not finalized_atomically:
                    await self._db.update_article_status(
                        article_id,
                        ArticleStatus.PUBLISHED,
                        published_at=article.published_at,
                        telegram_message_id=message_id,
                        thread_root_message_id=article.thread_root_message_id,
                        is_breaking=bool(getattr(article, "is_breaking", False)),
                    )

                # Track published story & message_id in current cycle history for zero-duplicate & live threading
                self._record_cycle_published_article(article)

                # Track event
                if article.event_fingerprint:
                    event = Event(
                        event_fingerprint=article.event_fingerprint,
                        event_title=article.original_title[:200],
                    )
                    await self._db.upsert_event(event)

                self._health.record_success("publishing")
                self._metrics.increment("articles_published")
                logger.info(
                    "[PUBLISHED] Article %d published to Telegram: msg_id=%d, reply_to=%s, title='%s' (score=%.2f, priority=%s)",
                    article_id,
                    message_id,
                    article.thread_root_message_id,
                    article.original_title[:60],
                    article.importance_score,
                    article.priority,
                )
                return True
            else:
                dup_media_reason = getattr(article, "_duplicate_media_reason", None)
                if dup_media_reason:
                    if require_global_guard and reservation_id and not global_lifecycle_closed:
                        await self._release_global_reservation_safe(
                            reservation_id, owner_token, "duplicate_media"
                        )
                        article._global_lifecycle_handled = True
                        global_lifecycle_closed = True
                    await self._db.update_article_status(
                        article_id,
                        ArticleStatus.SKIPPED,
                        error_message=f"SKIPPED [Duplicate Video/Image Media]: {dup_media_reason}"[:500],
                    )
                    await self._db.mark_url_skipped(
                        article.canonical_url or article.original_url,
                        title=article.original_title,
                        score=float(article.importance_score or 0.0),
                        reason="duplicate_perceptual_media",
                    )
                    self._metrics.increment("articles_duplicate")
                    logger.info(
                        "SKIPPED [Duplicate Video/Image Media] Article %s (%s): %s",
                        article_id,
                        article.source_name,
                        dup_media_reason,
                    )
                    return False

                watermark_reason = getattr(article, "_watermark_rejected_reason", None)
                if watermark_reason:
                    await self._db.update_article_status(
                        article_id,
                        ArticleStatus.SKIPPED,
                        error_message=f"SKIPPED [Watermark]: {watermark_reason}"[:500],
                    )
                    await self._db.mark_url_skipped(
                        article.canonical_url or article.original_url,
                        title=article.original_title,
                        score=float(article.importance_score or 0.0),
                        reason="unofficial_third_party_watermark",
                    )
                    self._metrics.increment("articles_skipped_watermark")
                    logger.info(
                        "[SKIPPED WATERMARK] Article %d (%s): %s",
                        article_id,
                        article.source_name,
                        watermark_reason,
                    )
                    return False

                telegram_outcome = getattr(article, "_telegram_outcome", "not_sent")
                if require_global_guard and telegram_outcome == "ambiguous":
                    if reservation_id and hasattr(self._db, "mark_global_ambiguous"):
                        with suppress(Exception):
                            await self._db.mark_global_ambiguous(
                                reservation_id=reservation_id,
                                owner_token=owner_token,
                                reason="telegram_ambiguous_none_return",
                                article_id=article_id,
                            )
                    article._global_lifecycle_handled = True
                    global_lifecycle_closed = True
                    self._health.record_failure(
                        "publishing",
                        "Ambiguous Telegram outcome for Global article (quarantined in PUBLISHING/AMBIGUOUS)",
                    )
                    self._metrics.increment("publish_failures")
                    logger.error(
                        "[GLOBAL AMBIGUOUS] Article %s returned ambiguous None from Telegram; keeping status=PUBLISHING to prevent duplicate Global post.",
                        article_id,
                    )
                    return False

                if require_global_guard and reservation_id and not global_lifecycle_closed:
                    await self._release_global_reservation_safe(
                        reservation_id, owner_token, telegram_outcome or "definitive_failure"
                    )
                    article._global_lifecycle_handled = True
                    global_lifecycle_closed = True

                # Publish failed — no message_id returned
                retry_count = await self._db.increment_retry(
                    article_id, "Telegram publish returned no message_id"
                )
                self._health.record_failure("publishing", "No message_id returned")
                self._metrics.increment("publish_failures")
                return False

        except asyncio.CancelledError:
            if renew_task is not None:
                renew_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await renew_task
                renew_task = None
            if require_global_guard and reservation_id and not global_lifecycle_closed:
                if send_started and not send_finished and hasattr(self._db, "mark_global_ambiguous"):
                    with suppress(Exception):
                        await asyncio.shield(
                            self._db.mark_global_ambiguous(
                                reservation_id=reservation_id,
                                owner_token=owner_token,
                                reason="publish_cancelled_mid_send",
                                article_id=article_id,
                            )
                        )
                else:
                    with suppress(Exception):
                        await asyncio.shield(
                            self._release_global_reservation_safe(
                                reservation_id, owner_token, "publish_cancelled_before_send"
                            )
                        )
                article._global_lifecycle_handled = True
                global_lifecycle_closed = True
            raise
        except Exception as e:
            telegram_outcome = getattr(article, "_telegram_outcome", "not_sent")
            is_ambiguous = (
                telegram_outcome == "ambiguous"
                or (
                    isinstance(e, (asyncio.TimeoutError, TimedOut, NetworkError, httpx.TimeoutException))
                    and not isinstance(e, (BadRequest, Forbidden, RetryAfter))
                )
            )
            if require_global_guard and reservation_id and not global_lifecycle_closed:
                if is_ambiguous and hasattr(self._db, "mark_global_ambiguous"):
                    with suppress(Exception):
                        await self._db.mark_global_ambiguous(
                            reservation_id=reservation_id,
                            owner_token=owner_token,
                            reason=f"publish_exception:{type(e).__name__}",
                            article_id=article_id,
                        )
                    article._global_lifecycle_handled = True
                    global_lifecycle_closed = True
                    logger.error(
                        "[GLOBAL AMBIGUOUS] Ambiguous publish error for article %d (%s): %s; quarantined in PUBLISHING/AMBIGUOUS.",
                        article_id, type(e).__name__, str(e)[:200],
                    )
                    self._health.record_failure("publishing", str(e))
                    self._metrics.increment("publish_failures")
                    return False

                await self._release_global_reservation_safe(
                    reservation_id, owner_token, f"definitive_exception:{type(e).__name__}"
                )
                article._global_lifecycle_handled = True
                global_lifecycle_closed = True

            article._publish_error_type = type(e).__name__
            logger.error("Publish error for article %d: %s", article_id, str(e)[:200])
            await self._db.increment_retry(article_id, str(e)[:500])
            self._health.record_failure("publishing", str(e))
            self._metrics.increment("publish_failures")
            return False
        finally:
            if renew_task is not None:
                renew_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await renew_task
            if require_global_guard and reservation_id and not global_lifecycle_closed:
                telegram_outcome = getattr(article, "_telegram_outcome", "not_sent")
                if telegram_outcome == "ambiguous" and hasattr(self._db, "mark_global_ambiguous"):
                    with suppress(Exception):
                        await self._db.mark_global_ambiguous(
                            reservation_id=reservation_id,
                            owner_token=owner_token,
                            reason="ambiguous_finally_exit",
                            article_id=article_id,
                        )
                else:
                    abort_reason = getattr(article, "_watermark_rejected_reason", None) or "early_exit"
                    await self._release_global_reservation_safe(
                        reservation_id, owner_token, f"aborted:{abort_reason}"
                    )
                article._global_lifecycle_handled = True

    @staticmethod
    def _candidate_priority_key(article: Article) -> tuple:
        """
        Rank higher credibility tiers and recognized official media ahead of
        unofficial social/OSINT accounts so official media always wins duplicate selection.
        """
        tier = get_source_tier(article.source_name)
        official_rank = 0 if is_official_media_source(article.source_name, article.original_url) else 1
        cred_rank = -ArticleExtractor.get_source_credibility(article.source_name)
        return (tier, official_rank, cred_rank, *article_selection_sort_key(article))

    async def evaluate_batch_candidates(
        self,
        articles: list[Article],
        extra_queue_refs: Optional[list[dict]] = None,
        *,
        eval_timebox_seconds: Optional[float] = None,
        cycle_start_monotonic: Optional[float] = None,
        concurrency: Optional[int] = None,
    ) -> tuple[list[Article], dict[str, int]]:
        """
        Pass 1 (concurrent zero-API validation, topic pre-filter, cross-source dedup
        under a semaphore + soft evaluation time-box) +
        Pass 2 (batched Gemini relevance scoring & three-way event matching with
        rule-based fallback if the evaluation time-box is hit).
        Returns `(eligible_articles, status_counts)`.
        """
        results = {"published": 0, "rejected": 0, "failed": 0}
        if not articles:
            return [], results

        start_ts = time.monotonic() if cycle_start_monotonic is None else float(cycle_start_monotonic)
        timebox = (
            float(eval_timebox_seconds)
            if eval_timebox_seconds is not None
            else float(getattr(config, "EVALUATION_SOFT_TIMEBOX_SECONDS", 85.0))
        )
        soft_deadline = start_ts + max(0.0, timebox)
        sem_limit = max(
            1,
            int(concurrency if concurrency is not None else getattr(config, "EVALUATION_CONCURRENCY", 5)),
        )
        io_timeout = float(getattr(config, "PRE_SCREEN_IO_TIMEOUT_SECONDS", 5.0))

        seed_refs = list(extra_queue_refs or [])
        if getattr(config, "ENABLE_SOURCE_VERIFICATION", True):
            prioritized = sorted(articles, key=self._candidate_priority_key)
        else:
            prioritized = sorted(articles, key=article_selection_sort_key)

        # Preload published history ONCE so concurrent Pass 1 tasks never issue N redundant DB reads
        preloaded_history: list[dict] = []
        hist_budget = max(0.5, min(io_timeout, max(0.0, soft_deadline - time.monotonic())))
        if time.monotonic() < soft_deadline:
            try:
                preloaded_history = await asyncio.wait_for(
                    self._get_published_history(), timeout=hist_budget
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "[TIMEOUT] Preloading published history exceeded %.1fs; proceeding with empty history.",
                    hist_budget,
                )
            except Exception as exc:
                logger.warning("Preloading published history failed (%s); proceeding.", str(exc)[:160])

        # Phase 1A: Concurrent pre-screening bounded by Semaphore and soft evaluation cutoff
        sem = asyncio.Semaphore(sem_limit)

        async def _screen_one(idx: int, art: Article) -> tuple[int, Article, Optional[bool]]:
            async with sem:
                if time.monotonic() >= soft_deadline:
                    return idx, art, None
                try:
                    ok = await self._local_pre_screen_candidate(
                        art,
                        extra_recent=seed_refs,
                        use_off_topic_prefilter=True,
                        same_batch_winners=None,
                        preloaded_history=preloaded_history,
                        io_timeout=io_timeout,
                        skip_transient_status_writes=True,
                    )
                    return idx, art, ok
                except Exception as exc:
                    logger.error("Batch pre-screen error for '%s': %s", art.original_title[:60], str(exc)[:200])
                    results["failed"] += 1
                    return idx, art, False

        completed_results: list[tuple[int, Article, Optional[bool]]] = []
        if time.monotonic() >= soft_deadline:
            logger.warning(
                "[TIMEBOX] Evaluation soft cutoff %.1fs already reached before Pass 1; deferring %d candidate(s).",
                timebox,
                len(prioritized),
            )
            return [], results

        tasks = [
            asyncio.create_task(_screen_one(idx, art))
            for idx, art in enumerate(prioritized)
        ]
        pending: set[asyncio.Task] = set(tasks)
        deferred_count = 0

        while pending:
            remaining = soft_deadline - time.monotonic()
            if remaining <= 0:
                break
            done, pending = await asyncio.wait(
                pending,
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for t in done:
                with suppress(asyncio.CancelledError, Exception):
                    completed_results.append(t.result())

        if pending:
            deferred_count += len(pending)
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        # Phase 1B: Deterministic priority-ordered in-memory same-batch dedup (0 extra DB/network calls)
        completed_results.sort(key=lambda item: item[0])
        pre_screened: list[Article] = []
        accepted_batch_refs: list[dict] = []

        for _, art, ok in completed_results:
            if ok is None:
                deferred_count += 1
                continue
            if not ok:
                results["rejected"] += 1
                continue

            if accepted_batch_refs:
                batch_dup = await self._semantic_dedup.check_duplicate(
                    art,
                    extra_recent=accepted_batch_refs,
                    recent_history=[],
                    allow_pending_cooldown=True,
                )
                if batch_dup.is_duplicate:
                    try:
                        await asyncio.wait_for(
                            self._reject_duplicate_event(
                                art,
                                matched_id=batch_dup.matched_id,
                                reason=batch_dup.reason,
                                score=float(art.importance_score or 0.0),
                                matched_title=batch_dup.matched_title,
                            ),
                            timeout=io_timeout,
                        )
                    except Exception:
                        pass
                    results["rejected"] += 1
                    continue
                if batch_dup.classification == OUTCOME_THREAD_UPDATE and batch_dup.thread_root_message_id is not None:
                    art.thread_root_message_id = int(batch_dup.thread_root_message_id)
                    art.is_thread_update = True

            pre_screened.append(art)
            accepted_batch_refs.append({
                "id": art.id,
                "source_name": art.source_name or "",
                "original_title": art.original_title or "",
                "original_summary": art.original_summary or "",
                "translated_title": art.translated_title or "",
                "category": art.category or "",
                "published_at": art.published_at or art.discovered_at or "",
                "telegram_message_id": getattr(art, "telegram_message_id", None),
                "thread_root_message_id": getattr(art, "thread_root_message_id", None),
                "is_published": False,
            })

        if deferred_count > 0:
            logger.warning(
                "[TIMEBOX] Evaluation cutoff %.1fs reached; proceeding to score & publish %d already-evaluated candidate(s) (deferred %d).",
                timebox,
                len(pre_screened),
                deferred_count,
            )

        if not pre_screened:
            return [], results

        # Cap candidates sent to Gemini to freshest & highest-priority items
        gemini_candidates, capped_overflow = select_top_candidates_for_gemini(
            pre_screened, max_candidates=MAX_GEMINI_CANDIDATES_PER_CYCLE
        )
        for overflow_art, cap_reason in capped_overflow:
            try:
                await asyncio.wait_for(
                    self._db.update_article_status(
                        overflow_art.id,
                        ArticleStatus.SKIPPED,
                        error_message=cap_reason,
                        importance_score=overflow_art.importance_score,
                        priority=overflow_art.priority,
                    ),
                    timeout=io_timeout,
                )
            except Exception:
                pass
            results["rejected"] += 1

        if not gemini_candidates:
            return [], results

        # Pass 2: Batched Gemini Importance Evaluation (bounded by remaining time-box)
        eligible: list[Article] = []
        accepted_event_refs: list[dict] = []
        try:
            remaining_eval = soft_deadline - time.monotonic()
            if remaining_eval <= 1.0:
                logger.warning(
                    "[TIMEBOX] Evaluation cutoff reached before Pass 2; using fast rule-based fallback for %d candidate(s).",
                    len(gemini_candidates),
                )
                evaluations = [
                    self._ranker._rule_based_fallback(a, "evaluation time-box reached")
                    for a in gemini_candidates
                ]
            else:
                try:
                    evaluations = await asyncio.wait_for(
                        self._ranker.evaluate_batch_relevance(
                            gemini_candidates, batch_size=GEMINI_RANK_BATCH_SIZE
                        ),
                        timeout=remaining_eval,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "[TIMEBOX] Batched Gemini scoring exceeded remaining %.1fs; falling back to rule-based scoring for %d candidate(s).",
                        remaining_eval,
                        len(gemini_candidates),
                    )
                    evaluations = [
                        self._ranker._rule_based_fallback(a, "evaluation time-box timeout")
                        for a in gemini_candidates
                    ]
            evaluated_pairs = list(zip(gemini_candidates, evaluations))

            if getattr(config, "ENABLE_SOURCE_VERIFICATION", True):
                for art, relevance in evaluated_pairs:
                    if relevance.passed:
                        self._populate_relevance_fields(art, relevance)
                recent_hist = preloaded_history
                batch_pool = list(self._cycle_corroboration_pool or articles)
                combined_hist = seed_refs + list(self._cycle_accepted_refs) + recent_hist
                for art, relevance in evaluated_pairs:
                    if relevance.passed:
                        x_extra = list(getattr(art, "_x_context_corroborations", []) or [])
                        corrob = compute_corroboration(
                            art,
                            batch_articles=batch_pool,
                            recent_history=combined_hist + x_extra,
                        )
                        apply_verification_guard(art, corrob)
                evaluated_pairs.sort(
                    key=lambda pair: self._candidate_priority_key(pair[0])
                )

            for art, relevance in evaluated_pairs:
                try:
                    if await self._apply_relevance_evaluation(
                        art,
                        relevance,
                        extra_recent=seed_refs + accepted_event_refs,
                        same_batch_winners=eligible,
                    ):
                        eligible.append(art)
                        accepted_event_refs.append({
                            "id": art.id,
                            "source_name": art.source_name or "",
                            "original_title": art.original_title or "",
                            "translated_title": art.translated_title or "",
                            "translated_summary": art.translated_summary or "",
                            "original_summary": art.original_summary or "",
                            "category": art.category or "",
                            "event_key": art.event_key or "",
                            "event_entities": list(art.event_entities or []),
                            "named_entities": art.named_entities or "",
                            "telegram_message_id": getattr(art, "telegram_message_id", None),
                            "thread_root_message_id": getattr(art, "thread_root_message_id", None),
                            "is_published": False,
                        })
                    else:
                        results["rejected"] += 1
                except Exception as exc:
                    logger.error("Relevance gate error for '%s': %s", art.original_title[:60], str(exc)[:200])
                    results["failed"] += 1
        except Exception as exc:
            logger.error("Batch relevance evaluation failed: %s", str(exc)[:200])
            results["failed"] += len(gemini_candidates)
            return [], results

        return eligible, results

    async def process_batch(
        self,
        articles: list[Article],
        max_publish: Optional[int] = None,
    ) -> dict[str, int]:
        """
        Evaluate candidates (filtering + cross-source batch dedup), enforce the
        elastic 5-of-8 Southern Kurdistan (Bashur) / Global quota, and publish
        selected winners in strict order:
          1. Genuine breaking emergencies
          2. Southern Kurdistan (Bashur) — Politics & War first
          3. Global & regional news
        """
        if not articles:
            return {"published": 0, "rejected": 0, "failed": 0}

        self._cycle_accepted_refs = []
        effective_limit = BATCH_PUBLISH_LIMIT if max_publish is None else max(0, max_publish)

        eligible, results = await self.evaluate_batch_candidates(articles)
        if not eligible:
            return results

        recent_published = await self._db.get_recent_published_articles(limit=8)
        plan = self._quota_balancer.select_batch(
            eligible,
            limit=effective_limit,
            recent_published=recent_published,
        )
        logger.info("[BALANCER] %s", plan.reason)

        reserves = sorted(plan.deferred, key=article_selection_sort_key)
        target_slots = len(plan.selected)

        for selected_art in plan.selected:
            try:
                published = await self._scrape_translate_and_publish(
                    selected_art, check_category_balancer=False
                )
                if published:
                    results["published"] += 1
                else:
                    results["rejected"] += 1
                    # Backfill empty slot elastically if reserve candidates exist
                    while reserves and results["published"] < target_slots:
                        backup = reserves.pop(0)
                        try:
                            if await self._scrape_translate_and_publish(backup, check_category_balancer=False):
                                results["published"] += 1
                                break
                            results["rejected"] += 1
                        except Exception as exc:
                            logger.error("Backup publish error: %s", str(exc)[:200])
                            results["failed"] += 1
            except Exception as exc:
                logger.error("Batch publish error for article %s: %s", selected_art.id, str(exc)[:200])
                results["failed"] += 1

        for leftover in reserves:
            try:
                await self._db.update_article_status(
                    leftover.id,
                    ArticleStatus.SKIPPED,
                    error_message="Deferred: outside 5-of-8 batch quota slots",
                    importance_score=leftover.importance_score,
                    priority=leftover.priority,
                )
            except Exception:
                pass
            results["rejected"] += 1

        return results
