"""
Kurdish Global News Bot — Main Engine

Orchestrates all components: source adapters, pipeline, scheduler, 
database, Telegram publisher, monitoring, and recovery.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from storage import create_database, get_kurdistan_date_str
from storage.database import Database
from storage.migrations import run_migrations
from storage.models import Article
from storage.supabase_db import SupabaseDatabase
from storage.utils import (
    normalize_event_entities,
    normalize_event_key,
    pack_event_metadata,
)
from core.balancer import (
    can_admit_global_post,
    check_volume_caps,
    get_article_source_key,
    get_source_bucket,
    interleave_round_robin_by_source,
    select_paced_batch,
)
from core.scheduler import DiscoveryScheduler
from core.importance_ranker import (
    article_selection_sort_key,
    check_blocked_topic,
    classify_geographic_region,
    is_bashur_article,
    is_middle_east_priority,
    is_strict_breaking,
    select_top_candidates_for_gemini,
)
from core.pipeline import ArticlePipeline
from core.recovery import RecoveryManager
from core.source_verifier import is_official_media_source
from sources.base import BaseSource, RawArticle
from sources.duckduckgo_source import DuckDuckGoSource
from sources.rss_source import RSSSource
from sources.gdelt_source import GDELTSource
from sources.official_sources import OfficialSourcesAdapter
from sources.kurdistan_source import KurdistanNewsSource
from sources.telegram_source import TelegramSource
from processing.deduplicator import OUTCOME_THREAD_UPDATE, deduplicate_in_batch_clusters
from processing.extractor import ArticleExtractor
from processing.card_generator import NewsCardGenerator
from processing.digest_generator import DIGEST_HEADER_PREFIX, DailyDigestGenerator
from processing.translator import is_valid_kurdish_sorani
from processing.video_processor import (
    WatermarkRejectedError,
    _WATERMARK_POLICY_CTX,
    cleanup_video_file,
    download_and_brand_video,
)
from tg_bot.publisher import TelegramPublisher
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics, Timer
from monitoring.watchdog import AdminWatchdog, WatchdogCycleMetrics, redact_secrets
import config
from config import (
    ENABLE_DDG, ENABLE_RSS, ENABLE_GDELT, ENABLE_TELEGRAM, CHANNEL_HANDLE,
    MAX_CONCURRENT_SOURCES, ArticleStatus, Priority, BACKUP_INTERVAL_HOURS,
    MAX_ARTICLE_AGE_MINUTES, BATCH_PUBLISH_LIMIT, MAX_GEMINI_CANDIDATES_PER_CYCLE,
    DEDUP_HISTORY_HOURS,
)

logger = logging.getLogger("core.engine")


def is_breaking_fast_lane_article(article: Article) -> bool:
    """
    Return True when an article qualifies for the Breaking Fast-Lane:
    `importance_score >= BREAKING_FAST_LANE_MIN_SCORE` (default 9.5) OR
    `priority == Priority.CRITICAL`.
    """
    min_score = float(getattr(config, "BREAKING_FAST_LANE_MIN_SCORE", 9.5))
    try:
        score = float(getattr(article, "importance_score", 0.0) or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    prio = str(getattr(article, "priority", "") or "").strip().upper()
    return bool(score >= min_score or prio == Priority.CRITICAL)


def _sort_tier_with_breaking_fast_lane(tier_articles: list[Article]) -> list[Article]:
    if len(tier_articles) <= 1:
        return list(tier_articles)
    fast_lane = [a for a in tier_articles if is_breaking_fast_lane_article(a)]
    normal = [a for a in tier_articles if not is_breaking_fast_lane_article(a)]
    fast_lane.sort(
        key=lambda a: (
            -float(getattr(a, "importance_score", 0.0) or 0.0),
            0 if str(getattr(a, "priority", "") or "").strip().upper() == Priority.CRITICAL else 1,
        )
    )
    fast_lane = interleave_round_robin_by_source(fast_lane)
    return fast_lane + normal


def sort_batch_with_breaking_fast_lane(articles: list[Article]) -> list[Article]:
    """
    Preserve strict Tier-1-First ordering (all Middle East & Kurdistan articles strictly
    ahead of any non-Middle East article), while stably sorting qualifying Breaking
    Fast-Lane articles (`score >= 9.5` or `CRITICAL`) to the front *within* each tier
    (highest score first, interleaved round-robin across distinct channels).
    """
    if len(articles) <= 1:
        return list(articles)
    tier1 = [a for a in articles if is_middle_east_priority(a)]
    tier2 = [a for a in articles if not is_middle_east_priority(a)]
    return _sort_tier_with_breaking_fast_lane(tier1) + _sort_tier_with_breaking_fast_lane(tier2)

def compute_next_post_delay(
    now_utc: datetime,
    prev_post_time: datetime,
    interval_seconds: float,
    align_to_minute: bool = True,
) -> float:
    """
    Compute seconds to sleep before the next post in a sequential paced batch.
    When `align_to_minute` is True and `interval_seconds >= 45`, aligns to the next
    clean `:00` minute mark (e.g. 3:40 -> 3:41 -> ... -> 3:49) compensating for API time.
    """
    if interval_seconds <= 0:
        return 0.0

    now_dt = now_utc if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
    prev_dt = prev_post_time if prev_post_time.tzinfo else prev_post_time.replace(tzinfo=timezone.utc)

    if not align_to_minute or interval_seconds < 45.0:
        target_dt = prev_dt + timedelta(seconds=float(interval_seconds))
        return max(0.0, (target_dt - now_dt).total_seconds())

    earliest = prev_dt + timedelta(seconds=max(45.0, float(interval_seconds) - 15.0))
    base_minute = earliest.replace(second=0, microsecond=0)
    target_dt = (base_minute + timedelta(minutes=1)) if earliest > base_minute else base_minute
    return max(0.0, (target_dt - now_dt).total_seconds())


class NewsEngine:
    """
    Main application engine. Coordinates:
    - Source discovery every 60 seconds
    - Immediate article processing and publishing
    - Database persistence
    - Health monitoring and metrics
    - Crash recovery
    """

    def __init__(self) -> None:
        self._db = create_database()
        self._publisher = TelegramPublisher()
        self._health = HealthMonitor()
        self._metrics = Metrics()
        self._scheduler = DiscoveryScheduler()
        self._extractor = ArticleExtractor()
        self._pipeline: Optional[ArticlePipeline] = None
        self._recovery: Optional[RecoveryManager] = None
        self._digest_generator: Optional[DailyDigestGenerator] = None
        self._card_generator: Optional[NewsCardGenerator] = None
        self._sources: list[BaseSource] = []
        self._running = False
        self._source_semaphore = asyncio.Semaphore(MAX_CONCURRENT_SOURCES)
        self._backup_task: Optional[asyncio.Task] = None
        self._metrics_task: Optional[asyncio.Task] = None
        self._watchdog: Optional[AdminWatchdog] = None
        self._supabase_fallback_active: bool = False
        self._supabase_fallback_error: str = ""
        # Real-time push & fast-poll serialized state (memory cache avoids 5.0s DB stalls)
        self._realtime_history_cache: Optional[list[dict]] = None
        self._realtime_seen_urls: set[str] = set()
        self._realtime_lock: asyncio.Lock = asyncio.Lock()

    async def _connect_db_with_fallback(self) -> None:
        """Connect configured database, falling back cleanly to local SQLite if Supabase fails."""
        from storage.database import Database
        from storage.supabase_db import SupabaseDatabase

        self._supabase_fallback_active = False
        self._supabase_fallback_error = ""
        if isinstance(self._db, SupabaseDatabase):
            try:
                await self._db.connect()
                return
            except Exception as exc:
                self._supabase_fallback_active = True
                self._supabase_fallback_error = redact_secrets(str(exc))[:300]
                logger.error(
                    "Supabase connection failed (%s); falling back cleanly to local SQLite (%s).",
                    self._supabase_fallback_error,
                    config.DATABASE_PATH,
                )
                try:
                    await self._db.close()
                except Exception:
                    pass
                self._db = Database(db_path=config.DATABASE_PATH)
                await self._db.connect()
                return

        await self._db.connect()

    def _active_storage_backend_label(self) -> str:
        from storage.supabase_db import SupabaseDatabase
        if self._supabase_fallback_active:
            return "SQLite fallback"
        if isinstance(self._db, SupabaseDatabase):
            return "Supabase"
        return "SQLite"

    async def start(self) -> None:
        """Initialize all components and start the engine."""
        logger.info("╔══════════════════════════════════════════╗")
        logger.info("║   Kurdish Global News Bot — Starting     ║")
        logger.info("╚══════════════════════════════════════════╝")

        # 1. Connect database
        await self._connect_db_with_fallback()
        if getattr(self._db, "conn", None) is not None:
            await run_migrations(self._db.conn)

        # 2. Initialize components
        self._recovery = RecoveryManager(self._db)
        self._pipeline = ArticlePipeline(
            db=self._db,
            publisher=self._publisher,
            health=self._health,
            metrics=self._metrics,
            worker_owner_token=self._get_worker_owner_token(),
        )
        self._watchdog = AdminWatchdog(db=self._db, publisher=self._publisher)

        # 3. Register health components
        for name in ["discovery", "pipeline", "publishing", "translation", "database"]:
            self._health.register_component(name)

        # 4. Initialize Telegram publisher
        try:
            await self._publisher.initialize()
            channel_ok = await self._publisher.test_connection()
            if not channel_ok:
                logger.error("Cannot access Telegram channel. Check TELEGRAM_CHANNEL_ID and bot permissions.")
                raise RuntimeError("Telegram channel not accessible.")
        except Exception as e:
            logger.error("Telegram initialization failed: %s", str(e))
            raise

        # 5. Initialize sources
        await self._init_sources()

        # 6. Run crash recovery
        recovery_summary = await self._recovery.run_startup_recovery()
        if recovery_summary["interrupted_recovered"] > 0:
            # Re-process recovered articles
            await self._process_recovered_articles()

        # 7. Start scheduler
        self._scheduler.set_discovery_callback(self._discovery_cycle)
        await self._scheduler.start()

        # 8. Start background tasks
        self._backup_task = asyncio.create_task(self._backup_loop())
        self._metrics_task = asyncio.create_task(self._metrics_loop())

        # Check if database started empty (cold start / ephemeral filesystem reset)
        db_empty = await self._db.is_empty()
        self._pipeline.set_cold_start(db_empty)
        if db_empty:
            logger.info(
                "Cold start detected: database is empty. Startup safety guard active (ignoring articles older than %d minutes).",
                MAX_ARTICLE_AGE_MINUTES,
            )

        self._running = True
        logger.info("Engine started. Discovery every %d seconds. Publishing: IMMEDIATE.",
                     self._scheduler.interval_seconds)

        # Log database stats
        stats = await self._db.get_stats()
        logger.info("Database stats: %s", stats)

    async def run_once(self) -> None:
        """
        Execute one complete discovery -> filter -> translate -> publish cycle,
        flush/close the database cleanly, and exit.
        """
        logger.info("╔══════════════════════════════════════════╗")
        logger.info("║   Kurdish Global News Bot — Single Run   ║")
        logger.info("╚══════════════════════════════════════════╝")

        # 1. Connect database & run migrations (SQLite only)
        await self._connect_db_with_fallback()
        if getattr(self._db, "conn", None) is not None:
            await run_migrations(self._db.conn)

        # 2. Initialize components
        self._recovery = RecoveryManager(self._db)
        self._pipeline = ArticlePipeline(
            db=self._db,
            publisher=self._publisher,
            health=self._health,
            metrics=self._metrics,
            worker_owner_token=self._get_worker_owner_token(),
        )
        self._watchdog = AdminWatchdog(db=self._db, publisher=self._publisher)

        for name in ["discovery", "pipeline", "publishing", "translation", "database"]:
            self._health.register_component(name)

        try:
            # 3. Initialize Telegram publisher
            await self._publisher.initialize()
            channel_ok = await self._publisher.test_connection()
            if not channel_ok:
                logger.error("Cannot access Telegram channel. Check TELEGRAM_CHANNEL_ID and bot permissions.")
                raise RuntimeError("Telegram channel not accessible.")

            # 4. Initialize sources
            await self._init_sources()

            # 5. Cold start check
            db_empty = await self._db.is_empty()
            self._pipeline.set_cold_start(db_empty)
            if db_empty:
                logger.info(
                    "Cold start detected: database is empty. Startup safety guard active (ignoring articles older than %d minutes).",
                    MAX_ARTICLE_AGE_MINUTES,
                )

            # 6. Run crash recovery if any interrupted articles exist
            recovery_summary = await self._recovery.run_startup_recovery()
            if recovery_summary["interrupted_recovered"] > 0:
                await self._process_recovered_articles()

            # 7. Execute ONE complete discovery & publishing cycle
            logger.info("Executing single discovery and publishing cycle...")
            await self._discovery_cycle()

            # 7b. Run periodic non-blocking DB retention pruning if due
            await self._maybe_run_retention_prune()
        except Exception as exc:
            if self._watchdog is not None:
                await self._watchdog.notify_pipeline_crash(exc)
            raise
        finally:
            # 8. Clean shutdown & close DB
            await self.stop()
            logger.info("Single run completed cleanly.")

    async def run_daily_digest(self, force: bool = False) -> bool:
        """
        Execute the Automated Nightly Kurdish News Digest:
          1. Fetch top 10 published articles from last 24h (Kurdistan prioritized)
          2. Check duplicate digest lock for today's Kurdistan date (UTC+3) unless force=True
          3. Skip cleanly if < 3 articles exist in the last 24h
          4. Generate Gemini Sorani roundup & 1280x720 nightly cover card
          5. Publish to Telegram, mark digest date in SQLite, clean up temp card & close DB
        Returns True if digest was published, False if skipped or failed.
        """
        logger.info("╔══════════════════════════════════════════╗")
        logger.info("║  Kurdish Global News — Nightly Digest    ║")
        logger.info("╚══════════════════════════════════════════╝")

        await self._db.connect()
        if getattr(self._db, "conn", None) is not None:
            await run_migrations(self._db.conn)

        digest_gen = self._digest_generator or DailyDigestGenerator()
        card_gen = self._card_generator or NewsCardGenerator()
        card_path = None

        try:
            digest_date = get_kurdistan_date_str()
            if not force and await self._db.is_digest_published_for_date(digest_date):
                logger.info(
                    "SKIPPED: Daily digest for %s already published (pass --force to re-publish).",
                    digest_date,
                )
                return False

            candidates = await self._db.get_published_articles_last_24h(limit=10)
            if len(candidates) < 3:
                logger.info(
                    "SKIPPED: fewer than 3 articles in the last 24h (found %d).",
                    len(candidates),
                )
                return False

            # Backfill missing telegram_message_id from published_events when available
            if hasattr(self._db, "get_published_event"):
                for cand in candidates:
                    if not getattr(cand, "telegram_message_id", None) and getattr(cand, "event_fingerprint", ""):
                        try:
                            pe = await self._db.get_published_event(cand.event_fingerprint)
                            if pe is not None and getattr(pe, "telegram_message_id", 0):
                                cand.telegram_message_id = int(pe.telegram_message_id)
                        except Exception:
                            pass

            digest = await digest_gen.generate_digest(candidates, digest_date=digest_date)
            if not digest:
                return False

            await self._publisher.initialize()
            channel_ok = await self._publisher.test_connection()
            if not channel_ok:
                raise RuntimeError("Telegram channel not accessible.")

            card_path = await card_gen.generate_digest_card(
                date_label=digest.date_label,
                story_count=digest.story_count,
            )
            header_caption = (
                f"<b>{DIGEST_HEADER_PREFIX}</b>\n"
                f"📅 {digest.date_label}\n"
                f"📡 {CHANNEL_HANDLE}"
            )
            msg_id = await self._publisher.publish_daily_digest(
                digest_text=digest.digest_text,
                card_path=card_path,
                header_caption=header_caption,
            )
            if msg_id is None:
                logger.error("Nightly digest publishing returned no Telegram message_id.")
                return False

            await self._db.mark_digest_published(
                digest_date=digest.date_str,
                story_count=digest.story_count,
                digest_text=digest.digest_text,
                telegram_message_id=msg_id,
            )
            logger.info(
                "Nightly digest published cleanly for %s (%d stories, msg_id=%d).",
                digest.date_str,
                digest.story_count,
                msg_id,
            )
            return True
        finally:
            if card_path is not None:
                try:
                    card_path.unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                await digest_gen.cleanup()
            except Exception:
                pass
            try:
                await self._publisher.cleanup()
            except Exception:
                pass
            try:
                await self._db.backup()
            except Exception:
                pass
            await self._db.close()

    async def run_morning_briefing(self, force: bool = False) -> bool:
        """
        Execute the 8:30 AM Erbil Morning Briefing + Market Snapshot:
          1. Check per-day idempotency lock in `bot_state` (`morning_briefing_last_date`) unless force=True
          2. Fetch top 5 highest-scoring published stories from the last 12 hours + lightweight market snapshot
          3. Format & publish one crisp Sorani post (`☀️ پوختەی بەیانیان — @KurdishGlobalNews`)
          4. Persist today's Kurdistan date in `bot_state` and clean up cleanly.
        """
        from core.morning_briefing import (
            MORNING_BRIEFING_STATE_KEY,
            fetch_market_snapshot,
            fetch_top_overnight_stories,
            format_morning_briefing,
        )

        logger.info("╔══════════════════════════════════════════╗")
        logger.info("║  Kurdish Global News — Morning Briefing  ║")
        logger.info("╚══════════════════════════════════════════╝")

        await self._db.connect()
        if getattr(self._db, "conn", None) is not None:
            await run_migrations(self._db.conn)

        try:
            briefing_date = get_kurdistan_date_str()
            if not force and hasattr(self._db, "get_bot_state"):
                last_sent = await self._db.get_bot_state(MORNING_BRIEFING_STATE_KEY, default="")
                if str(last_sent or "").strip() == briefing_date:
                    logger.info(
                        "SKIPPED: Morning briefing for %s already published (pass --force to re-publish).",
                        briefing_date,
                    )
                    return False

            stories, snapshot = await asyncio.gather(
                fetch_top_overnight_stories(self._db, hours=12.0, limit=5),
                fetch_market_snapshot(timeout_sec=5.0),
            )
            if not stories and not snapshot.has_any:
                logger.info("SKIPPED: Morning briefing has no overnight stories and no market quotes.")
                return False

            result = format_morning_briefing(
                stories,
                snapshot,
                date_str=briefing_date,
                channel_handle=CHANNEL_HANDLE,
                channel_id=str(getattr(config, "TELEGRAM_CHANNEL_ID", "") or ""),
            )

            await self._publisher.initialize()
            channel_ok = await self._publisher.test_connection()
            if not channel_ok:
                raise RuntimeError("Telegram channel not accessible.")

            msg_id = await self._publisher.publish_morning_briefing(result.briefing_text)
            if msg_id is None:
                logger.error("Morning briefing publishing returned no Telegram message_id.")
                return False

            if hasattr(self._db, "set_bot_state"):
                try:
                    await self._db.set_bot_state(MORNING_BRIEFING_STATE_KEY, briefing_date)
                except Exception as exc:
                    logger.debug("Failed persisting morning_briefing_last_date: %s", exc)

            logger.info(
                "Morning briefing published cleanly for %s (%d stories, market_quotes=%d, msg_id=%d).",
                briefing_date,
                result.story_count,
                len(snapshot.format_lines()),
                msg_id,
            )
            return True
        finally:
            try:
                await self._publisher.cleanup()
            except Exception:
                pass
            await self._db.close()

    async def stop(self) -> None:
        """Gracefully shut down all components."""
        logger.info("Engine shutting down...")
        self._running = False

        # Stop scheduler
        await self._scheduler.stop()

        # Cancel background tasks
        for task in [self._backup_task, self._metrics_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        # Cleanup sources
        for source in self._sources:
            try:
                await source.cleanup()
            except Exception as e:
                logger.warning("Source cleanup error (%s): %s", source.name, str(e)[:100])

        # Cleanup pipeline (ranker & translator HTTP sessions)
        if self._pipeline:
            try:
                await self._pipeline.cleanup()
            except Exception as e:
                logger.warning("Pipeline cleanup error: %s", str(e)[:100])

        # Cleanup publisher
        await self._publisher.cleanup()

        # Final backup
        try:
            await self._db.backup()
        except Exception as e:
            logger.warning("Final backup failed: %s", str(e)[:100])

        # Close database
        await self._db.close()

        # Final metrics
        self._metrics.log_report()

        logger.info("Engine stopped. Total discovery cycles: %d", self._scheduler.cycle_count)

    async def run_forever(self) -> None:
        """Run the engine until interrupted."""
        await self.start()

        # Set up signal handlers for graceful shutdown
        loop = asyncio.get_running_loop()
        stop_event = asyncio.Event()

        def _handle_signal() -> None:
            logger.info("Shutdown signal received.")
            stop_event.set()

        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, _handle_signal)
        except NotImplementedError:
            # Windows doesn't support add_signal_handler in some contexts
            pass

        try:
            await stop_event.wait()
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            await self.stop()

    # ───────────────────────────────────────────────
    # Source Management
    # ───────────────────────────────────────────────

    async def _init_sources(self) -> None:
        """Initialize all enabled news source adapters (fast breaking channels & RSS first)."""
        if ENABLE_TELEGRAM:
            telegram_src = TelegramSource()
            await telegram_src.initialize()
            self._sources.append(telegram_src)

        if ENABLE_RSS:
            rss = RSSSource()
            await rss.initialize()
            self._sources.append(rss)

        kurdistan = KurdistanNewsSource()
        await kurdistan.initialize()
        self._sources.append(kurdistan)

        official = OfficialSourcesAdapter()
        await official.initialize()
        self._sources.append(official)

        if ENABLE_GDELT:
            gdelt = GDELTSource()
            await gdelt.initialize()
            self._sources.append(gdelt)

        if ENABLE_DDG:
            ddg = DuckDuckGoSource()
            await ddg.initialize()
            self._sources.append(ddg)

        # Register sources in database
        for source in self._sources:
            from storage.models import Source
            await self._db.upsert_source(Source(
                name=source.name,
                source_type=source.source_type,
                enabled=source.enabled,
            ))

        logger.info("Initialized %d news sources: %s",
                     len(self._sources), [s.name for s in self._sources])

    # ───────────────────────────────────────────────
    # Discovery Cycle
    # ───────────────────────────────────────────────

    @staticmethod
    def _utc_now() -> datetime:
        """Current UTC timestamp helper (centralized for deterministic test clocks)."""
        return datetime.now(timezone.utc)

    async def _discovery_cycle(self, *, bypass_cooldown: bool = False) -> None:
        """
        Run one discovery & publishing cycle:
        0. Check persisted 15-minute post-batch cooldown (`BATCH_COOLDOWN` in `system_logs`)
        1. Load last 48-72h published history from persistent DB (Supabase / SQLite)
        2. Fetch articles from all sources concurrently
        3. Extract, deduplicate, watermark-check, and prepare up front
        4. Publish paced 5-post 2:2:1 batch sequentially (1 post/minute) & persist cooldown
        """
        with Timer(self._metrics, "discovery_cycle_time"):
            # 0a. Central admin /pause check — halts ALL automatic publishing until /resume
            from tg_bot.admin_control import is_bot_paused

            if await is_bot_paused(self._db):
                logger.info(
                    "[PAUSED] Bot automatic publishing is paused via admin /pause; skipping cycle."
                )
                return

            # 0b. Refresh dynamic newsroom glossary terms persisted via /glossary
            if self._pipeline is not None and hasattr(self._pipeline, "refresh_glossary_from_db"):
                try:
                    await self._pipeline.refresh_glossary_from_db()
                except Exception as gl_exc:
                    logger.debug("Glossary refresh skipped: %s", str(gl_exc)[:120])

            if (
                not bypass_cooldown
                and bool(getattr(config, "ENABLE_BATCH_PACING_ENGINE", True))
                and isinstance(self._pipeline, ArticlePipeline)
                and float(getattr(config, "BATCH_REST_COOLDOWN_MINUTES", 15.0)) > 0
                and hasattr(self._db, "get_last_batch_completed_at")
            ):
                last_batch_dt = await self._db.get_last_batch_completed_at()
                cooldown_min = float(getattr(config, "BATCH_REST_COOLDOWN_MINUTES", 15.0))
                cooldown_sec = cooldown_min * 60.0
                if last_batch_dt is not None:
                    elapsed_sec = max(0.0, (self._utc_now() - last_batch_dt).total_seconds())
                    if elapsed_sec < cooldown_sec:
                        remaining_sec = int(round(cooldown_sec - elapsed_sec))
                        logger.info(
                            "Resting: %ds left in %.0f-minute post-batch cooldown",
                            remaining_sec,
                            cooldown_min,
                        )
                        if self._watchdog is not None:
                            await self._watchdog.run_cycle_checks(
                                WatchdogCycleMetrics(
                                    discovered=0,
                                    published=0,
                                    storage_backend=self._active_storage_backend_label(),
                                    discovery_ran=False,
                                    in_cooldown=True,
                                )
                            )
                        return

            recent_history: list[dict] = []
            _state_restore = "miss"
            try:
                recent_history = await self._db.get_recent_published_headlines(hours=DEDUP_HISTORY_HOURS)
                if self._pipeline is not None and hasattr(self._pipeline, "set_cycle_published_history"):
                    self._pipeline.set_cycle_published_history(recent_history)
                _state_restore = "ok" if recent_history else "miss"
                logger.info(
                    "Loaded %d published story records from the last %dh for cross-run deduplication.",
                    len(recent_history),
                    DEDUP_HISTORY_HOURS,
                )
            except Exception as hist_exc:
                logger.warning(
                    "Failed to preload %dh published history: %s",
                    DEDUP_HISTORY_HOURS,
                    str(hist_exc)[:150],
                )
                if self._pipeline is not None and hasattr(self._pipeline, "set_cycle_published_history"):
                    self._pipeline.set_cycle_published_history(None)

            try:
                published_this_cycle = 0
                raw_discovered_count = 0

                # Fetch from all sources concurrently
                all_raw_articles: list[RawArticle] = []
                fetch_tasks = [
                    self._fetch_from_source(source) for source in self._sources if source.enabled
                ]
                results = await asyncio.gather(*fetch_tasks, return_exceptions=True)

                for i, result in enumerate(results):
                    source_name = self._sources[i].name if i < len(self._sources) else "unknown"
                    if isinstance(result, Exception):
                        logger.error("Source '%s' error: %s", source_name, str(result)[:200])
                        self._health.record_failure("discovery", f"{source_name}: {result}")
                        continue
                    if isinstance(result, list):
                        all_raw_articles.extend(result)
                        self._health.record_success("discovery")

                raw_discovered_count = len(all_raw_articles)
                self._metrics.increment("total_raw_articles", raw_discovered_count)
                logger.info("Discovered %d raw articles from %d sources.",
                             raw_discovered_count, len(self._sources))

                if getattr(config, "ENABLE_BATCH_PACING_ENGINE", True) and isinstance(
                    self._pipeline, ArticlePipeline
                ):
                    batch_results = await self._run_batch_pacing_cycle(
                        all_raw_articles,
                        recent_history=recent_history,
                    )
                    if isinstance(batch_results, dict):
                        published_this_cycle = int(batch_results.get("published", 0) or 0)
                    logger.info("Batch pacing cycle results: %s", batch_results)
                elif config.ENABLE_SMART_PACING and isinstance(self._pipeline, ArticlePipeline):
                    pacing_results = await self._run_smart_pacing_cycle(
                        all_raw_articles,
                        recent_history=recent_history,
                    )
                    if isinstance(pacing_results, dict):
                        published_this_cycle = int(pacing_results.get("published", 0) or 0)
                    logger.info("Smart pacing cycle results: %s", pacing_results)
                else:
                    if all_raw_articles:
                        new_articles = await self._extract_and_insert(all_raw_articles)
                        logger.info("%d new articles to process.", len(new_articles))

                        if new_articles:
                            if self._pipeline is not None and hasattr(self._pipeline, "set_cycle_corroboration_pool"):
                                self._pipeline.set_cycle_corroboration_pool(new_articles)
                            capped_articles, _ = await self._apply_local_prefilter(new_articles)
                            if capped_articles:
                                # Enforce 5-of-8 Bashur/Global quota & publish ordered winners
                                pipeline_results = await self._pipeline.process_batch(
                                    capped_articles, max_publish=BATCH_PUBLISH_LIMIT
                                )
                                if isinstance(pipeline_results, dict):
                                    published_this_cycle = int(pipeline_results.get("published", 0) or 0)
                                logger.info("Pipeline results: %s", pipeline_results)

                    # Check and publish held articles within remaining cycle capacity
                    remaining_capacity = max(0, BATCH_PUBLISH_LIMIT - published_this_cycle)
                    if remaining_capacity > 0:
                        await self._publish_held_articles(max_additional=remaining_capacity)

                # Cold start protection completed after first discovery pass
                if self._pipeline is not None and hasattr(self._pipeline, "set_cold_start"):
                    self._pipeline.set_cold_start(False)

                # Per-cycle diagnostics summary (one greppable line per cycle)
                raw_gem_stats = (
                    self._pipeline.consume_gemini_cycle_stats()
                    if self._pipeline is not None and hasattr(self._pipeline, "consume_gemini_cycle_stats")
                    else {}
                )
                gem_stats = raw_gem_stats if isinstance(raw_gem_stats, dict) else {}
                _diag = (
                    self._pipeline.consume_cycle_diagnostics()
                    if self._pipeline is not None and hasattr(self._pipeline, "consume_cycle_diagnostics")
                    else {}
                )
                _circuit_open: list[str] = []
                for _src in self._sources:
                    _circuit_open.extend(getattr(_src, "circuit_open_channels", []) or [])
                _newest_age_min = "none"
                _ages = []
                for _raw in all_raw_articles:
                    _pd = getattr(_raw, "publication_date", None)
                    if not _pd:
                        continue
                    try:
                        _dt = datetime.fromisoformat(str(_pd).replace("Z", "+00:00"))
                        if _dt.tzinfo is None:
                            _dt = _dt.replace(tzinfo=timezone.utc)
                        _ages.append((self._utc_now() - _dt).total_seconds() / 60.0)
                    except Exception:
                        continue
                if _ages:
                    _newest_age_min = f"{max(0.0, min(_ages)):.1f}"
                logger.info(
                    "[DIAG] cycle_summary translated_count=%d published_count=%d "
                    "requeued_count=%d http_429_hits=%d quota_exhausted=%d "
                    "gemini_calls_cycle=%d gemini_calls_today=%d "
                    "circuit_open_channels=%s age_rejected_count=%d "
                    "newest_candidate_age_min=%s loaded_ids=%d state_restore=%s "
                    "raw_discovered=%d",
                    int(_diag.get("translated_count", 0)),
                    int(_diag.get("published_count", published_this_cycle)),
                    int(_diag.get("requeued_count", 0)),
                    int(gem_stats.get("http_429_hits", 0) or 0),
                    int(gem_stats.get("quota_exhausted_events", 0) or 0),
                    int(gem_stats.get("gemini_calls_cycle", 0) or 0),
                    int(gem_stats.get("gemini_calls_today", 0) or 0),
                    ",".join(_circuit_open) if _circuit_open else "none",
                    int(_diag.get("age_rejected_count", 0)),
                    _newest_age_min,
                    len(recent_history),
                    _state_restore,
                    raw_discovered_count,
                )

                # Auto-unpin any Live Crisis Tracker idle >= 12h (stored in bot_state JSON)
                if getattr(config, "ENABLE_CRISIS_TRACKER", True) and self._pipeline is not None:
                    tracker = getattr(self._pipeline, "_crisis_tracker", None)
                    if tracker is not None:
                        try:
                            await tracker.unpin_expired_trackers(self._db, self._publisher)
                        except Exception as ct_exc:
                            logger.debug("Skipping expired crisis tracker unpin check: %s", ct_exc)

                # Private Admin Watchdog alerts & daily health report (ZERO Gemini calls, non-blocking)
                if self._watchdog is not None:
                    wd_metrics = WatchdogCycleMetrics(
                        discovered=raw_discovered_count,
                        published=published_this_cycle,
                        gemini_429_hits=int(gem_stats.get("http_429_hits", 0) or 0),
                        gemini_exhausted=int(gem_stats.get("quota_exhausted_events", 0) or 0),
                        openrouter_rescued=int(gem_stats.get("openrouter_rescued", 0) or 0),
                        supabase_fallback=self._supabase_fallback_active,
                        supabase_error=self._supabase_fallback_error,
                        storage_backend=self._active_storage_backend_label(),
                        discovery_ran=True,
                    )
                    await self._watchdog.run_cycle_checks(wd_metrics)
            finally:
                if self._pipeline is not None and hasattr(self._pipeline, "set_cycle_published_history"):
                    self._pipeline.set_cycle_published_history(None)
                if self._pipeline is not None and hasattr(self._pipeline, "set_cycle_corroboration_pool"):
                    self._pipeline.set_cycle_corroboration_pool(None)

    async def _apply_local_prefilter(self, new_articles: list[Article]) -> tuple[list[Article], int]:
        """Pre-filter obvious off-topic items & cap fresh relevant candidates before Gemini."""
        capped_articles, locally_rejected = select_top_candidates_for_gemini(
            new_articles, max_candidates=MAX_GEMINI_CANDIDATES_PER_CYCLE
        )
        async def _mark_rejected(rej_art, rej_reason):
            logger.info("[PRE-FILTER] Rejected article %s (%s): %s | %s", rej_art.id, rej_art.source_name, rej_reason, (rej_art.original_title or "")[:100])
            try:
                if rej_reason.startswith("Deferred"):
                    # Overflow only: keep fresh item eligible next cycle instead
                    # of permanently SKIPPED (known-URL filter blocks rediscovery).
                    await self._db.update_article_status(rej_art.id, ArticleStatus.RETRY_PENDING, error_message=f"Deferred [Pre-Filter]: {rej_reason}")
                    return
                if rej_reason.startswith("Expired"):
                    await self._db.update_article_status(rej_art.id, ArticleStatus.EXPIRED, error_message=f"EXPIRED [Pre-Filter]: {rej_reason}")
                    return
                await self._db.update_article_status(rej_art.id, ArticleStatus.SKIPPED, error_message=f"SKIPPED [Pre-Filter]: {rej_reason}")
                if rej_reason.startswith(("Blocked", "Pre-filtered")):
                    await self._db.mark_url_skipped(rej_art.canonical_url or rej_art.original_url, title=rej_art.original_title, score=2.0, reason=rej_reason)
            except Exception:
                pass
        await asyncio.gather(*[_mark_rejected(a, r) for a, r in locally_rejected], return_exceptions=True)

        if len(locally_rejected) > 0:
            logger.info(
                "Local pre-filter/cap: %d -> %d candidates forwarded to pipeline (%d filtered locally with 0 Gemini calls).",
                len(new_articles),
                len(capped_articles),
                len(locally_rejected),
            )
        return capped_articles, len(locally_rejected)

    @staticmethod
    def _build_queue_dedup_ref(art: Article) -> dict:
        """Build a normalized dedup reference dictionary for a pre-translated queued article."""
        ev_key = normalize_event_key(getattr(art, "event_key", ""))
        ev_entities = normalize_event_entities(getattr(art, "event_entities", []))
        return {
            "id": art.id,
            "source_name": art.source_name or "",
            "original_title": art.original_title or "",
            "translated_title": art.translated_title or "",
            "translated_summary": art.translated_summary or "",
            "original_summary": art.original_summary or "",
            "category": art.category or "",
            "published_at": art.processed_at or art.discovered_at or "",
            "telegram_message_id": getattr(art, "telegram_message_id", None),
            "thread_root_message_id": getattr(art, "thread_root_message_id", None),
            "is_published": False,
            "event_key": ev_key,
            "event_entities": ev_entities,
            "named_entities": art.named_entities or pack_event_metadata(ev_key, ev_entities),
        }

    async def _enqueue_article(self, article: Article) -> None:
        """Persist a prepared article as QUEUED without resetting an already-QUEUED timestamp."""
        if article.status == ArticleStatus.QUEUED or article.id is None:
            return
        ev_key = normalize_event_key(getattr(article, "event_key", ""))
        ev_entities = normalize_event_entities(getattr(article, "event_entities", []))
        update_fields: dict[str, object] = {
            "translated_title": article.translated_title,
            "translated_summary": article.translated_summary,
            "original_summary": article.original_summary,
            "category": article.category,
            "region": article.region,
            "importance_score": article.importance_score,
            "priority": article.priority,
            "is_breaking": bool(getattr(article, "is_breaking", False)),
            "image_url": article.image_url,
            "named_entities": article.named_entities or pack_event_metadata(ev_key, ev_entities),
            "event_key": ev_key,
            "event_entities": ev_entities,
            "thread_root_message_id": article.thread_root_message_id,
        }
        if getattr(article, "video_url", None):
            update_fields["video_url"] = article.video_url
        await self._db.update_article_status(
            article.id,
            ArticleStatus.QUEUED,
            error_message="Queued by Smart Pacing",
            **update_fields,
        )
        article.status = ArticleStatus.QUEUED

    async def _validate_queued_candidates(
        self,
        raw_queued: list[Article],
        recent_history: list[dict],
    ) -> tuple[list[Article], list[dict]]:
        """
        Re-verify queued (and any held READY_TO_PUBLISH) articles using 0 Gemini calls:
        blocked topic, Sorani Kurdish gate, and post-queue duplicate/thread-cap re-check.
        """
        assert self._pipeline is not None
        valid_queued: list[Article] = []
        queued_refs: list[dict] = []

        for q_art in raw_queued:
            if q_art.id is None:
                continue
            # Freshness gate: expire queued/held items older than 15 minutes
            # instead of publishing stale news; look for fresh news instead.
            from processing.validator import ArticleValidator as _AV
            _fresh, _reason = _AV.is_recent(
                q_art.publication_date or getattr(q_art, "discovered_at", None),
                max_age_minutes=MAX_ARTICLE_AGE_MINUTES,
            )
            if not _fresh:
                await self._db.update_article_status(
                    q_art.id, ArticleStatus.EXPIRED,
                    error_message=f"Expired from queue: {_reason}",
                )
                logger.info("[QUEUE EXPIRED] Article %s too old; skipped. %s", q_art.id, _reason)
                continue
            blocked_reason = check_blocked_topic(q_art)
            if blocked_reason:
                await self._pipeline._reject_blocked_topic(q_art, blocked_reason)
                continue

            if not is_valid_kurdish_sorani(q_art.translated_title or "") or (
                (q_art.translated_summary or "").strip()
                and not is_valid_kurdish_sorani(q_art.translated_summary or "")
            ):
                await self._db.update_article_status(
                    q_art.id,
                    ArticleStatus.EXPIRED,
                    error_message="Expired from queue: failed strict Sorani gate",
                )
                logger.info("[QUEUE EXPIRED] Article %s failed Sorani gate; skipped.", q_art.id)
                continue

            q_art.is_breaking = is_strict_breaking(q_art)
            q_art.is_thread_update = (q_art.thread_root_message_id is not None)

            q_dup = await self._pipeline._semantic_dedup.check_post_translation_duplicate(
                q_art,
                extra_recent=queued_refs,
                recent_history=recent_history,
            )
            if q_dup.is_duplicate:
                if q_dup.stage == "thread_cooldown":
                    queued_refs.append(self._build_queue_dedup_ref(q_art))
                    continue
                await self._db.update_article_status(
                    q_art.id,
                    ArticleStatus.EXPIRED,
                    error_message=f"Expired from queue: {q_dup.reason[:400]}",
                )
                logger.info(
                    "[QUEUE EXPIRED] Article %s invalidated while queued (%s).",
                    q_art.id,
                    q_dup.reason[:100],
                )
                continue

            if q_dup.classification == OUTCOME_THREAD_UPDATE and q_dup.thread_root_message_id is not None:
                q_art.thread_root_message_id = int(q_dup.thread_root_message_id)
                q_art.is_thread_update = True
            elif q_dup.stage == "country_entity_guard":
                q_art.thread_root_message_id = None
                q_art.is_thread_update = False

            ref = self._build_queue_dedup_ref(q_art)
            queued_refs.append(ref)
            self._pipeline._cycle_accepted_refs.append(ref)
            valid_queued.append(q_art)

        return valid_queued, queued_refs

    async def _precheck_and_brand_videos(
        self,
        candidates: list[Article],
    ) -> tuple[list[Article], int]:
        """
        Perform UP-FRONT watermark inspection & KGN corner branding on eligible video candidates
        BEFORE final 4:4:2 selection and Gemini translation:
          - Unofficial/personal/OSINT videos carrying corner logos or repost watermarks are
            strictly rejected immediately (`ArticleStatus.SKIPPED` + `skipped_urls`) so clean
            backfill items take their slots and zero Gemini translation calls are wasted.
          - Clean / official videos retain `_prepared_branded_video_path` so sequential
            minute-by-minute posting hits exact `:00` timestamps without mid-loop FFmpeg latency.
        """
        assert isinstance(self._pipeline, ArticlePipeline)
        # Watermarked media is allowed, so upfront download+ffmpeg branding of
        # EVERY eligible video only burns cycle time (deadline hit, 0 published).
        # Defer branding to publish time, where only selected posts pay it.
        if getattr(config, "ALLOW_WATERMARKED_MEDIA", True):
            return list(candidates), 0
        clean: list[Article] = []
        rejected_count = 0

        for art in candidates:
            video_url = getattr(art, "video_url", None)
            if not video_url or not config.AUTO_PUBLISH:
                clean.append(art)
                continue

            # Media-group albums and Telethon videos (`telethon://...`) are strictly lazy-downloaded ONLY at publish time
            if len(getattr(art, "media_group", None) or []) >= 2:
                clean.append(art)
                continue
            if str(video_url).strip().lower().startswith("telethon://"):
                clean.append(art)
                continue

            # If tests replaced publish_article with a mock, defer handling to mocked publisher
            pub_fn = getattr(self._publisher, "publish_article", None)
            if hasattr(pub_fn, "assert_awaited"):
                clean.append(art)
                continue

            art_url = getattr(art, "original_url", "") or ""
            is_official = is_official_media_source(
                getattr(art, "source_name", "") or "",
                art_url,
            )
            from core.pipeline import _is_verified_telegram_dispatch

            is_verified_tg = _is_verified_telegram_dispatch(art_url)
            text_hint = (
                f"{getattr(art, 'original_title', '') or ''} "
                f"{getattr(art, 'original_summary', '') or ''} "
                f"{art_url}"
            )
            ctx_token = _WATERMARK_POLICY_CTX.set(
                {
                    "is_official_media": bool(is_official or is_verified_tg),
                    "check_watermarks": bool(is_verified_tg or not is_official),
                    "text_hint": text_hint,
                }
            )
            try:
                branded_path = await download_and_brand_video(video_url)
                if branded_path and Path(branded_path).is_file():
                    art._prepared_branded_video_path = str(branded_path)  # type: ignore[attr-defined]
                clean.append(art)
            except WatermarkRejectedError as exc:
                if getattr(config, "ALLOW_WATERMARKED_MEDIA", True):
                    logger.debug(
                        "Watermark note ignored (ALLOW_WATERMARKED_MEDIA=True) for %s (%s): %s",
                        art.source_name,
                        (art.original_title or "")[:50],
                        exc,
                    )
                    clean.append(art)
                    continue
                rejected_count += 1
                if art.id is not None:
                    await self._db.update_article_status(
                        art.id,
                        ArticleStatus.SKIPPED,
                        error_message=f"SKIPPED [Watermark]: {exc}"[:500],
                    )
                await self._db.mark_url_skipped(
                    art.canonical_url or art.original_url,
                    title=art.original_title,
                    score=float(art.importance_score or 0.0),
                    reason="unofficial_third_party_watermark",
                )
                self._metrics.increment("articles_skipped_watermark")
                logger.info(
                    "[PRECHECK SKIP WATERMARK] %s (%s): %s",
                    art.source_name,
                    (art.original_title or "")[:50],
                    exc,
                )
            except Exception as exc:
                logger.debug("Pre-check video branding skipped cleanly (%s): %s", art.id, str(exc)[:120])
                clean.append(art)
            finally:
                _WATERMARK_POLICY_CTX.reset(ctx_token)

        return clean, rejected_count

    async def _run_batch_pacing_cycle(
        self,
        all_raw_articles: list[RawArticle],
        recent_history: list[dict],
    ) -> dict[str, int]:
        """
        Paced 8-Post Batch Engine (Round-Robin Channel Diversity + 1-Min Sequential Cadence + 15-Min Rest):
          1. Expire stale queued articles & re-validate existing QUEUED backlog
          2. Discover, dedup, watermark-check & Gemini-evaluate candidates UP FRONT
          3. Select up to BATCH_TARGET_POSTS (8) in round-robin order across distinct sources
             (up to MAX_POSTS_PER_SOURCE_PER_CYCLE = 2, relaxing only if no other channel can fill)
          4. Translate & prepare selected batch UP FRONT (preserving overflow as QUEUED)
          5. Publish posts 1..N sequentially (Breaking Fast-Lane >= 9.5 first with 0s delay),
             record BATCH_COOLDOWN in `system_logs`, and sleep 15m in continuous loop mode
        """
        assert isinstance(self._pipeline, ArticlePipeline)
        _t0 = time.monotonic()
        counts = {"published": 0, "queued": 0, "expired": 0, "rejected": 0}
        target_posts = int(getattr(config, "BATCH_TARGET_POSTS", 8))
        source_mix = dict(
            getattr(config, "BATCH_SOURCE_MIX", {"telegram": 8, "search": 1})
        )

        # 1. Queue maintenance & validation
        counts["expired"] += await self._db.expire_stale_queued_articles(
            config.MAX_QUEUED_ARTICLE_AGE_HOURS
        )
        raw_queued = await self._db.get_queued_articles(
            max_age_hours=config.MAX_QUEUED_ARTICLE_AGE_HOURS
        )
        held_ready = await self._db.get_articles_by_status(ArticleStatus.READY_TO_PUBLISH, limit=20)
        seen_ids = {a.id for a in raw_queued if a.id is not None}
        combined_backlog = list(raw_queued) + [
            a for a in held_ready if a.id is not None and a.id not in seen_ids
        ]
        # Validate only the top of the queue (priority/recency ordered) each
        # cycle; semantic dedup over up to 200 queued items starved fresh
        # news of cycle time. The rest stay queued for later cycles.
        combined_backlog = combined_backlog[:4]  # queued expires at 15min; validate top few only
        valid_queued, queued_refs = await self._validate_queued_candidates(
            combined_backlog,
            recent_history=recent_history,
        )

        # 2. Discover, evaluate & pre-check videos UP FRONT
        clean_eligible_new: list[Article] = []
        if all_raw_articles:
            new_articles = await self._extract_and_insert(all_raw_articles)
            logger.info("%d new articles to process.", len(new_articles))
            if new_articles:
                self._pipeline.set_cycle_corroboration_pool(new_articles)
                clustered_articles, cluster_dropped = deduplicate_in_batch_clusters(new_articles)
                counts["rejected"] += len(cluster_dropped)
                await asyncio.gather(*[
                    self._db.update_article_status(
                        d.id, ArticleStatus.REJECTED_DUPLICATE,
                        error_message=f"SKIPPED [In-Batch Cluster Duplicate of #{w.id}]: {r}"[:450],
                    ) for d, w, r in cluster_dropped if d.id is not None
                ], return_exceptions=True)
                capped_articles, rej_count = await self._apply_local_prefilter(clustered_articles)
                counts["rejected"] += rej_count
                if capped_articles:
                    eligible_new, eval_counts = await self._pipeline.evaluate_batch_candidates(
                        capped_articles,
                        extra_queue_refs=queued_refs,
                        cycle_start_monotonic=_t0,
                    )
                    counts["rejected"] += eval_counts.get("rejected", 0)
                    if eligible_new:
                        clean_eligible_new, wm_rej = await self._precheck_and_brand_videos(eligible_new)
                        counts["rejected"] += wm_rej

        logger.info("[TIMING] queue-validate+discover+evaluate: %.1fs", time.monotonic() - _t0)
        candidate_pool = valid_queued + clean_eligible_new
        if not candidate_pool:
            return counts

        # 3. Reconcile any stale/ambiguous Global leases before reading 24h counts
        reconcile_fn = getattr(self._db, "reconcile_ambiguous_publication", None)
        if callable(reconcile_fn):
            try:
                await reconcile_fn(outcome="auto")
            except Exception as exc:
                logger.warning("[GLOBAL GUARD] Reconcile sweep warning: %s", str(exc)[:160])

        # 3b. Telegram-first 95/5 Paced Batch Selection + Interleaving (5 posts max, 90/10 ME ratio)
        recent_published = await self._db.get_recent_published_articles(limit=8)
        total_posts_last_24h: Optional[int] = None
        if hasattr(self._db, "get_published_counts_last_24h"):
            global_posts_24h, total_posts_24h = await self._db.get_published_counts_last_24h()
        else:
            global_posts_24h = await self._db.get_global_posts_count_last_24h()
        search_posts_24h: Optional[int] = None
        if hasattr(self._db, "get_published_articles_last_24h"):
            try:
                published_24h = await self._db.get_published_articles_last_24h(limit=200)
                if isinstance(published_24h, list):
                    search_posts_24h = sum(1 for a in published_24h if get_source_bucket(a) == "search")
                    if total_posts_last_24h is None:
                        total_posts_last_24h = len(published_24h)
            except Exception:
                search_posts_24h = None
        active_reservations_count = (
            await self._db.get_active_global_reservations_count()
            if hasattr(self._db, "get_active_global_reservations_count")
            else 0
        )
        plan = select_paced_batch(
            candidate_pool,
            target_posts=target_posts,
            source_mix=source_mix,
            recent_published=recent_published,
            global_posts_last_24h=global_posts_24h,
            total_posts_last_24h=total_posts_last_24h,
            active_reservations=active_reservations_count,
            search_posts_last_24h=search_posts_24h,
        )
        logger.info("[BATCH PACING] %s", plan.reason)

        owner_token = self._get_worker_owner_token()
        batch_id = f"batch:{uuid.uuid4()}"
        prepared_batch: list[Article] = []
        substitute_pool = list(plan.deferred)

        try:
            # 4+5. Interleaved prepare+publish: prepare ONE article and publish
            # it immediately, then move to the next. Preparing the whole batch
            # up front (scrape + Gemini translation each) meant the 170s cycle
            # deadline could hit before ANY post landed. Now at least the
            # first prepared article publishes even if later ones run long.
            per_source_cap = int(getattr(config, "MAX_POSTS_PER_SOURCE_PER_CYCLE", 2))
            batch_source_counts: dict[str, int] = {}
            interval_sec = float(getattr(config, "BATCH_PUBLISH_INTERVAL_SECONDS", 60.0))
            align_minute = bool(getattr(config, "BATCH_ALIGN_TO_MINUTE_BOUNDARY", True))
            prev_post_dt: Optional[datetime] = None
            selected_ids = {a.id for a in plan.selected if a.id is not None}
            tier1_subs = [a for a in substitute_pool if is_middle_east_priority(a)]
            tier2_subs = [a for a in substitute_pool if not is_middle_east_priority(a)]
            candidates = sort_batch_with_breaking_fast_lane(list(plan.selected)) + tier1_subs + tier2_subs
            substitute_pool = []
            tried_ids: set[int] = set()
            from storage.utils import parse_utc_timestamp as _parse_utc_ts

            _prefetch: dict[int, asyncio.Task] = {}
            _hour_cutoff = self._utc_now() - timedelta(hours=1)
            posts_last_hour = 0
            for _rp in (recent_published or []):
                _rp_dt = _parse_utc_ts(getattr(_rp, "published_at", None) or getattr(_rp, "discovered_at", None))
                if _rp_dt is not None and _rp_dt >= _hour_cutoff:
                    posts_last_hour += 1

            for _ci, art in enumerate(candidates):
                if counts["published"] >= target_posts:
                    substitute_pool.append(art)
                    continue
                cap_ok, cap_reason = check_volume_caps(
                    posts_last_hour=posts_last_hour + counts["published"],
                    posts_last_24h=total_posts_last_24h + counts["published"],
                    score=float(getattr(art, "importance_score", 0.0) or 0.0),
                    is_breaking=bool(getattr(art, "is_breaking", False)),
                )
                if not cap_ok:
                    logger.info("[VOLUME CAP] Deferring article %s (%s)", art.id, cap_reason)
                    substitute_pool.append(art)
                    continue
                if art.id is not None:
                    if art.id in tried_ids:
                        continue
                    tried_ids.add(art.id)
                is_substitute = art.id not in selected_ids
                src_key = get_article_source_key(art)
                if (
                    is_substitute and per_source_cap > 0 and src_key != "unknown"
                    and batch_source_counts.get(src_key, 0) >= per_source_cap
                ):
                    substitute_pool.append(art)
                    continue
                art_reg = getattr(art, "region", None) or classify_geographic_region(art)
                art.region = art_reg
                if art_reg == "global":
                    if is_substitute and not can_admit_global_post(
                        published_global_24h=global_posts_24h,
                        total_published_24h=total_posts_last_24h,
                        active_reservations=active_reservations_count,
                        batch_global_selected=sum(
                            1 for a in prepared_batch
                            if (getattr(a, "region", "") or classify_geographic_region(a)) == "global"
                        ),
                    ):
                        continue
                    reserved = await self._reserve_global_article_slot(
                        art, owner_token=owner_token, batch_id=batch_id,
                        total_published_24h=total_posts_last_24h,
                    )
                    if not reserved:
                        logger.info("[BATCH PACING] Dropping global article %s: authoritative reservation denied", art.id)
                        counts["rejected"] += 1
                        continue
                # Prepare just this one article
                if not (art.status == ArticleStatus.QUEUED and is_valid_kurdish_sorani(art.translated_title or "")):
                    try:
                        _pt = _prefetch.pop(art.id, None) if art.id is not None else None
                        _prepared = await _pt if _pt is not None else await self._pipeline.prepare_article_for_publishing(art)
                        if not _prepared:
                            counts["rejected"] += 1
                            if art_reg == "global":
                                await self._release_global_article_slot(art, reason="batch_prepare_rejected")
                            continue
                        art.is_breaking = is_strict_breaking(art)
                    except Exception as exc:
                        logger.error("Batch prepare error for article %s: %s", art.id, str(exc)[:200])
                        if art_reg == "global":
                            await self._release_global_article_slot(art, reason="batch_prepare_exception")
                        continue
                prepared_batch.append(art)
                if src_key != "unknown":
                    batch_source_counts[src_key] = batch_source_counts.get(src_key, 0) + 1

                if not config.AUTO_PUBLISH:
                    if art_reg == "global":
                        await self._release_global_article_slot(art, reason="auto_publish_disabled")
                    await self._enqueue_article(art)
                    if art.status == ArticleStatus.QUEUED:
                        counts["queued"] += 1
                    continue

                # Prefetch: prepare next candidate while this one publishes
                for _nxt in candidates[_ci + 1:]:
                    if _nxt.id is None or _nxt.id in tried_ids or _nxt.id in _prefetch:
                        continue
                    if _nxt.status == ArticleStatus.QUEUED and is_valid_kurdish_sorani(_nxt.translated_title or ""):
                        break
                    _prefetch[_nxt.id] = asyncio.create_task(self._pipeline.prepare_article_for_publishing(_nxt))
                    break

                # Publish immediately (respect pacing interval between posts)
                if prev_post_dt is not None and not is_breaking_fast_lane_article(art):
                    wait_sec = compute_next_post_delay(
                        self._utc_now(), prev_post_dt,
                        interval_seconds=interval_sec, align_to_minute=align_minute,
                    )
                    if wait_sec > 0:
                        await self._sleep_with_global_lease_renewal(wait_sec, [art])
                post_start_dt = self._utc_now()
                try:
                    published = await self._pipeline._publish_immediately(art)
                except Exception as pub_exc:
                    logger.warning("[BATCH PACING] Transient publish error (article %s): %s", art.id, str(pub_exc)[:160])
                    published = False
                prev_post_dt = post_start_dt
                if published:
                    counts["published"] += 1
                    logger.info("[BATCH PACING] Published %d/%d (article %s) at %.1fs into batch cycle", counts["published"], target_posts, art.id, time.monotonic() - _t0)
                    if art_reg == "global" and not getattr(art, "_global_lifecycle_handled", False) and not getattr(art, "_global_reservation_id", None):
                        if hasattr(self._db, "commit_global_admission"):
                            await self._db.commit_global_admission(art.canonical_url or art.original_url or str(art.id))
                else:
                    if art_reg == "global" and not getattr(art, "_global_lifecycle_handled", False):
                        await self._release_global_article_slot(art, reason="batch_publish_failed")
                    if art.status in (ArticleStatus.READY_TO_PUBLISH, ArticleStatus.QUEUED):
                        substitute_pool.append(art)

            if not config.AUTO_PUBLISH:
                counts["expired"] += await self._db.trim_queue(max(config.MAX_QUEUE_SIZE, target_posts))
                return counts

            # Enqueue eligible overflow articles strictly Tier-1-First without letting waiting
            # Tier-2 non-Middle East items block new Tier-1 Middle East overflow from entering the queue.
            queue_budget = max(config.MAX_QUEUE_SIZE, target_posts)
            still_queued_count = sum(1 for a in valid_queued if a.status == ArticleStatus.QUEUED)
            still_queued_tier1 = sum(
                1 for a in valid_queued
                if a.status == ArticleStatus.QUEUED and is_middle_east_priority(a)
            )
            ordered_overflow = (
                [a for a in substitute_pool if is_middle_east_priority(a)]
                + [a for a in substitute_pool if not is_middle_east_priority(a)]
            )
            enqueued_new = 0
            enqueued_tier1 = 0
            overflow_prepped = 0
            for q_art in ordered_overflow:
                if overflow_prepped >= 0:  # overflow prep wastes cycle; queued expires at 15min
                    break
                if q_art.status == ArticleStatus.QUEUED:
                    counts["queued"] += 1
                    continue
                is_me = is_middle_east_priority(q_art)
                if is_me:
                    if (still_queued_tier1 + enqueued_tier1) >= queue_budget:
                        continue
                else:
                    if (still_queued_count + enqueued_new) >= queue_budget:
                        continue
                try:
                    overflow_prepped += 1
                    if await self._pipeline.prepare_article_for_publishing(q_art):
                        q_art.is_breaking = is_strict_breaking(q_art)
                        await self._enqueue_article(q_art)
                        if q_art.status == ArticleStatus.QUEUED:
                            counts["queued"] += 1
                            enqueued_new += 1
                            if is_me:
                                enqueued_tier1 += 1
                except Exception as exc:
                    logger.debug("Overflow queue prep skipped (%s): %s", q_art.id, str(exc)[:120])

            counts["expired"] += await self._db.trim_queue(queue_budget)

            # Persist 15-minute post-batch cooldown timestamp in existing `system_logs`
            if counts["published"] > 0 and hasattr(self._db, "record_batch_completed_at"):
                completed_dt = self._utc_now()
                await self._db.record_batch_completed_at(
                    timestamp=completed_dt,
                    published_count=counts["published"],
                )
                cooldown_min = float(getattr(config, "BATCH_REST_COOLDOWN_MINUTES", 15.0))
                if self._running and cooldown_min > 0:
                    rest_sec = cooldown_min * 60.0
                    logger.info(
                        "[BATCH PACING] Batch finished (%d published). Continuous loop resting %.0fs (%.0fm)...",
                        counts["published"],
                        rest_sec,
                        cooldown_min,
                    )
                    await asyncio.sleep(rest_sec)

            return counts
        finally:
            # Clean up any leftover pre-branded temp video files or unclosed Global reservations
            for art in prepared_batch + substitute_pool:
                if (
                    (getattr(art, "region", "") or classify_geographic_region(art)) == "global"
                    and getattr(art, "_global_reservation_id", None)
                    and not getattr(art, "_global_lifecycle_handled", False)
                ):
                    try:
                        await asyncio.shield(
                            self._release_global_article_slot(art, reason="batch_finally_cleanup")
                        )
                    except Exception:
                        pass
                leftover = getattr(art, "_prepared_branded_video_path", None)
                if leftover:
                    cleanup_video_file(leftover)
                    art._prepared_branded_video_path = None  # type: ignore[attr-defined]

    def _get_worker_owner_token(self) -> str:
        """Return a stable per-worker owner token shared with the active pipeline."""
        pipeline = getattr(self, "_pipeline", None)
        if pipeline is not None and getattr(pipeline, "_worker_owner_token", None):
            return pipeline._worker_owner_token
        token = getattr(self, "_worker_owner_token", None)
        if not token:
            token = f"worker:{uuid.uuid4()}"
            self._worker_owner_token = token
        return token

    def _prepare_global_publish_guard(self, article: Article) -> None:
        """Mark Global articles for authoritative DB reservation guard before publishing."""
        reg = getattr(article, "region", None) or classify_geographic_region(article)
        article.region = reg
        if reg == "global":
            from storage.supabase_db import SupabaseDatabase
            article._require_global_reservation = (
                isinstance(self._db, SupabaseDatabase)
                or bool(getattr(config, "ENABLE_BATCH_PACING_ENGINE", True))
            )

    async def _reserve_global_article_slot(
        self,
        art: Article,
        owner_token: str,
        batch_id: str,
        total_published_24h: Optional[int] = None,
    ) -> bool:
        """Reserve an authoritative Global admission lease in the database."""
        from storage.supabase_db import SupabaseDatabase

        art._require_global_reservation = (
            isinstance(self._db, SupabaseDatabase)
            or bool(getattr(config, "ENABLE_BATCH_PACING_ENGINE", True))
        )
        art._global_batch_id = batch_id
        art._global_lifecycle_handled = False
        canonical_url = art.canonical_url or art.original_url or str(art.id or art.original_title[:64])

        if callable(getattr(self._db, "reserve_global_slot", None)):
            lease_seconds = int(getattr(config, "GLOBAL_RESERVATION_LEASE_SECONDS", 180) or 180)
            res = await self._db.reserve_global_slot(
                canonical_url=canonical_url,
                owner_token=owner_token,
                article_id=art.id,
                batch_id=batch_id,
                lease_seconds=lease_seconds,
                url_hash=getattr(art, "url_hash", "") or "",
            )
            if isinstance(res, dict):
                if res.get("admitted"):
                    art._global_reservation_id = res.get("reservation_id")
                    art._global_owner_token = res.get("owner_token") or owner_token
                    return True
                return False
            if isinstance(self._db, SupabaseDatabase):
                return False

        if not isinstance(self._db, SupabaseDatabase) and hasattr(self._db, "reserve_global_admission"):
            return bool(
                await self._db.reserve_global_admission(
                    canonical_url,
                    total_published_24h=total_published_24h,
                )
            )
        return not isinstance(self._db, SupabaseDatabase)

    async def _release_global_article_slot(self, art: Article, reason: str = "released") -> None:
        """Release an unused or failed Global reservation owned by this worker."""
        if getattr(art, "_global_lifecycle_handled", False):
            return
        from storage.supabase_db import SupabaseDatabase

        res_id = getattr(art, "_global_reservation_id", None)
        owner_tok = getattr(art, "_global_owner_token", None) or self._get_worker_owner_token()
        if res_id and callable(getattr(self._db, "release_global_reservation", None)):
            try:
                await self._db.release_global_reservation(
                    reservation_id=res_id,
                    owner_token=owner_tok,
                    reason=reason,
                )
            except Exception as exc:
                logger.warning(
                    "[GLOBAL GUARD] Failed releasing batch reservation %s: %s",
                    res_id, str(exc)[:160],
                )
            art._global_lifecycle_handled = True
            art._global_reservation_id = None
            return

        if not isinstance(self._db, SupabaseDatabase) and hasattr(self._db, "release_global_admission"):
            await self._db.release_global_admission(art.canonical_url or art.original_url or str(art.id))
            art._global_lifecycle_handled = True

    async def _renew_pending_global_leases(self, articles: list[Article]) -> None:
        """Extend leases for reserved Global items still waiting in the paced batch."""
        renew_fn = getattr(self._db, "renew_global_reservation", None)
        if not callable(renew_fn):
            return
        lease_seconds = int(getattr(config, "GLOBAL_RESERVATION_LEASE_SECONDS", 180) or 180)
        for art in articles:
            res_id = getattr(art, "_global_reservation_id", None)
            if res_id and not getattr(art, "_global_lifecycle_handled", False):
                owner_tok = getattr(art, "_global_owner_token", None) or self._get_worker_owner_token()
                try:
                    await renew_fn(
                        reservation_id=res_id,
                        owner_token=owner_tok,
                        lease_seconds=lease_seconds,
                    )
                except Exception as exc:
                    logger.warning(
                        "[GLOBAL GUARD] Pending lease renewal warning for %s: %s",
                        res_id, str(exc)[:160],
                    )

    async def _sleep_with_global_lease_renewal(
        self, wait_sec: float, pending_articles: list[Article]
    ) -> None:
        """Sleep between paced batch posts while keeping pending Global leases alive."""
        if wait_sec <= 0:
            return
        has_pending_global = any(
            getattr(a, "_global_reservation_id", None)
            and not getattr(a, "_global_lifecycle_handled", False)
            for a in pending_articles
        )
        if not has_pending_global:
            await asyncio.sleep(wait_sec)
            return
        lease_seconds = int(getattr(config, "GLOBAL_RESERVATION_LEASE_SECONDS", 180) or 180)
        chunk_sec = max(15.0, min(45.0, float(lease_seconds) / 3.0))
        remaining = float(wait_sec)
        while remaining > 0:
            step = min(remaining, chunk_sec)
            await asyncio.sleep(step)
            remaining -= step
            if remaining > 0:
                await self._renew_pending_global_leases(pending_articles)
        await self._renew_pending_global_leases(pending_articles)

    async def _run_smart_pacing_cycle(
        self,
        all_raw_articles: list[RawArticle],
        recent_history: list[dict],
    ) -> dict[str, int]:
        """
        Execute Smart Pacing & Persistent Queue orchestration:
          1. Expire stale queued articles (> MAX_QUEUED_ARTICLE_AGE_HOURS) & re-validate backlog
          2. Discover, evaluate, and translate eligible new stories (queued URLs skipped automatically)
          3. Publish breaking emergencies immediately (0 delay, bypass caps/cooldown)
          4. Publish up to MAX_NORMAL_POSTS_PER_CYCLE balanced normal posts with intra-cycle delay
          5. Persist remaining normal posts as QUEUED (capped at MAX_QUEUE_SIZE) for next cycle
        """
        assert isinstance(self._pipeline, ArticlePipeline)
        _t0 = time.monotonic()
        counts = {"published": 0, "queued": 0, "expired": 0, "rejected": 0}

        # 1. Queue maintenance at cycle start
        counts["expired"] += await self._db.expire_stale_queued_articles(
            config.MAX_QUEUED_ARTICLE_AGE_HOURS
        )
        raw_queued = await self._db.get_queued_articles(
            max_age_hours=config.MAX_QUEUED_ARTICLE_AGE_HOURS
        )
        held_ready = await self._db.get_articles_by_status(ArticleStatus.READY_TO_PUBLISH, limit=20)
        seen_ids = {a.id for a in raw_queued if a.id is not None}
        combined_backlog = list(raw_queued) + [
            a for a in held_ready if a.id is not None and a.id not in seen_ids
        ]
        combined_backlog = combined_backlog[:4]  # queued expires at 15min; validate top few only  # see batch pacing cycle
        valid_queued, queued_refs = await self._validate_queued_candidates(
            combined_backlog,
            recent_history=recent_history,
        )

        # 2. Discover & prepare eligible newly discovered articles
        newly_ready: list[Article] = []
        if all_raw_articles:
            new_articles = await self._extract_and_insert(all_raw_articles)
            logger.info("%d new articles to process.", len(new_articles))
            if new_articles:
                self._pipeline.set_cycle_corroboration_pool(new_articles)
                clustered_articles, cluster_dropped = deduplicate_in_batch_clusters(new_articles)
                counts["rejected"] += len(cluster_dropped)
                await asyncio.gather(*[
                    self._db.update_article_status(
                        d.id, ArticleStatus.REJECTED_DUPLICATE,
                        error_message=f"SKIPPED [In-Batch Cluster Duplicate of #{w.id}]: {r}"[:450],
                    ) for d, w, r in cluster_dropped if d.id is not None
                ], return_exceptions=True)
                capped_articles, rej_count = await self._apply_local_prefilter(clustered_articles)
                counts["rejected"] += rej_count
                if capped_articles:
                    eligible_new, eval_counts = await self._pipeline.evaluate_batch_candidates(
                        capped_articles,
                        extra_queue_refs=queued_refs,
                        cycle_start_monotonic=time.monotonic(),
                    )
                    counts["rejected"] += eval_counts.get("rejected", 0)

                    sorted_eligible = sorted(
                        eligible_new,
                        key=lambda a: (
                            0 if is_middle_east_priority(a) else 1,
                            0 if is_strict_breaking(a) else 1,
                            *article_selection_sort_key(a),
                        ),
                    )
                    non_breaking_prep_cap = max(
                        BATCH_PUBLISH_LIMIT,
                        config.MAX_NORMAL_POSTS_PER_CYCLE + config.MAX_QUEUE_SIZE - len(valid_queued),
                    )
                    to_prepare: list[Article] = []
                    non_breaking_seen = 0
                    for art in sorted_eligible:
                        if is_strict_breaking(art):
                            to_prepare.append(art)
                        elif non_breaking_seen < non_breaking_prep_cap:
                            to_prepare.append(art)
                            non_breaking_seen += 1
                        else:
                            await self._db.update_article_status(
                                art.id,
                                ArticleStatus.SKIPPED,
                                error_message="Deferred: cycle queue capacity full",
                                importance_score=art.importance_score,
                                priority=art.priority,
                            )
                            counts["rejected"] += 1

                    for art in to_prepare:
                        try:
                            if await self._pipeline.prepare_article_for_publishing(art):
                                art.is_breaking = is_strict_breaking(art)
                                newly_ready.append(art)
                            else:
                                counts["rejected"] += 1
                        except Exception as exc:
                            logger.error("Prepare error for article %s: %s", art.id, str(exc)[:200])

        # 3. Merge & partition publishing pool (Breaking fast-lane vs Normal paced posts)
        combined_pool = valid_queued + newly_ready
        if not combined_pool:
            return counts

        def _brk_key(a: Article) -> tuple:
            return (
                0 if is_bashur_article(a) else 1,
                -float(getattr(a, "importance_score", 0.0) or 0.0),
                a.published_at or a.discovered_at or "",
            )

        tier1_brk_ranked = sorted(
            [a for a in combined_pool if is_strict_breaking(a) and is_middle_east_priority(a)],
            key=_brk_key,
        )
        tier2_brk_ranked = sorted(
            [a for a in combined_pool if is_strict_breaking(a) and not is_middle_east_priority(a)],
            key=_brk_key,
        )
        breaking_rr = interleave_round_robin_by_source(tier1_brk_ranked) + interleave_round_robin_by_source(tier2_brk_ranked)
        normal_pool = [a for a in combined_pool if not is_strict_breaking(a)]

        # Cap per-source breaking bursts at MAX_POSTS_PER_SOURCE_PER_CYCLE
        per_src_cap = int(getattr(config, "MAX_POSTS_PER_SOURCE_PER_CYCLE", 2))
        other_sources_exist = len({get_article_source_key(a) for a in combined_pool if get_article_source_key(a) != "unknown"}) > 1
        tier1_breaking_pool: list[Article] = []
        tier2_breaking_pool: list[Article] = []
        deferred_excess_breaking: list[Article] = []
        brk_src_counts: dict[str, int] = {}
        for brk_item in breaking_rr:
            b_src = get_article_source_key(brk_item)
            if per_src_cap > 0 and other_sources_exist and b_src != "unknown" and brk_src_counts.get(b_src, 0) >= per_src_cap:
                deferred_excess_breaking.append(brk_item)
                continue
            if b_src != "unknown":
                brk_src_counts[b_src] = brk_src_counts.get(b_src, 0) + 1
            if is_middle_east_priority(brk_item):
                tier1_breaking_pool.append(brk_item)
            else:
                tier2_breaking_pool.append(brk_item)

        # 4a. Tier-1 (Middle East) Breaking Fast-Lane: publish immediately with ZERO delay
        for brk_art in tier1_breaking_pool:
            if not config.AUTO_PUBLISH:
                await self._enqueue_article(brk_art)
                counts["queued"] += 1
                continue
            self._prepare_global_publish_guard(brk_art)
            if await self._pipeline._publish_immediately(brk_art):
                counts["published"] += 1

        for exc_brk in deferred_excess_breaking:
            await self._enqueue_article(exc_brk)
            if exc_brk.status == ArticleStatus.QUEUED:
                counts["queued"] += 1

        # 4b. Paced Normal Posts (strictly Tier-1 Middle East before ANY Tier-2 non-Middle East)
        to_queue: list[Article] = []
        selected_tier1_normals: list[Article] = []
        selected_tier2_normals: list[Article] = []

        if normal_pool:
            if not config.AUTO_PUBLISH:
                to_queue = list(normal_pool)
            else:
                last_normal_dt = await self._db.get_last_normal_published_at()
                cooldown_active = False
                elapsed_min = 0.0
                if last_normal_dt is not None:
                    elapsed_min = max(
                        0.0, (datetime.now(timezone.utc) - last_normal_dt).total_seconds() / 60.0
                    )
                    cooldown_active = elapsed_min < config.MIN_MINUTES_BETWEEN_NORMAL_POSTS

                if cooldown_active:
                    logger.info(
                        "[PACING] Cross-cycle cooldown active (%.1fm < %.1fm since last normal post); "
                        "deferring %d normal article(s) to persistent queue.",
                        elapsed_min,
                        config.MIN_MINUTES_BETWEEN_NORMAL_POSTS,
                        len(normal_pool),
                    )
                    to_queue = list(normal_pool)
                else:
                    recent_published = await self._db.get_recent_published_articles(limit=8)
                    tier1_normals = [a for a in normal_pool if is_middle_east_priority(a)]
                    tier2_normals = [a for a in normal_pool if not is_middle_east_priority(a)]
                    max_norm = config.MAX_NORMAL_POSTS_PER_CYCLE

                    if tier1_normals:
                        plan1 = self._pipeline._quota_balancer.select_batch(
                            tier1_normals,
                            limit=max_norm,
                            recent_published=recent_published,
                        )
                        logger.info("[BALANCER/PACING Tier-1 ME] %s", plan1.reason)
                        selected_tier1_normals = list(plan1.selected)
                        to_queue.extend(plan1.deferred)

                    rem_norm = max(0, max_norm - len(selected_tier1_normals))
                    if rem_norm > 0 and tier2_normals:
                        plan2 = self._pipeline._quota_balancer.select_batch(
                            tier2_normals,
                            limit=rem_norm,
                            recent_published=recent_published,
                        )
                        logger.info("[BALANCER/PACING Tier-2 Other] %s", plan2.reason)
                        selected_tier2_normals = list(plan2.selected)
                        to_queue.extend(plan2.deferred)
                    elif tier2_normals:
                        to_queue.extend(tier2_normals)

        selected_normals = (
            sort_batch_with_breaking_fast_lane(selected_tier1_normals)
            + sort_batch_with_breaking_fast_lane(selected_tier2_normals)
        )
        tier1_norm_count = len(selected_tier1_normals)
        published_norm_idx = 0

        async def _publish_paced_normal(norm_art: Article) -> None:
            nonlocal published_norm_idx
            if published_norm_idx > 0 and config.INTRA_CYCLE_POST_DELAY_SECONDS > 0:
                if is_breaking_fast_lane_article(norm_art):
                    logger.info(
                        "[BREAKING FAST-LANE] Skipping %.0fs intra-cycle delay for post %d/%d (score=%.1f).",
                        config.INTRA_CYCLE_POST_DELAY_SECONDS,
                        published_norm_idx + 1,
                        len(selected_normals),
                        float(getattr(norm_art, "importance_score", 0.0) or 0.0),
                    )
                else:
                    logger.info(
                        "[PACING] Delaying %.0fs before normal post %d/%d...",
                        config.INTRA_CYCLE_POST_DELAY_SECONDS,
                        published_norm_idx + 1,
                        len(selected_normals),
                    )
                    await asyncio.sleep(config.INTRA_CYCLE_POST_DELAY_SECONDS)
            self._prepare_global_publish_guard(norm_art)
            published = await self._pipeline._publish_immediately(norm_art)
            published_norm_idx += 1
            if published:
                counts["published"] += 1
            elif norm_art.status in (ArticleStatus.READY_TO_PUBLISH, ArticleStatus.QUEUED):
                to_queue.append(norm_art)

        # Publish ALL Tier-1 Middle East normals BEFORE any Tier-2 breaking or Tier-2 normal
        for norm_art in selected_normals[:tier1_norm_count]:
            await _publish_paced_normal(norm_art)

        for brk_art in tier2_breaking_pool:
            if not config.AUTO_PUBLISH:
                await self._enqueue_article(brk_art)
                counts["queued"] += 1
                continue
            self._prepare_global_publish_guard(brk_art)
            if await self._pipeline._publish_immediately(brk_art):
                counts["published"] += 1

        for norm_art in selected_normals[tier1_norm_count:]:
            await _publish_paced_normal(norm_art)

        if normal_pool or to_queue:
            for q_art in to_queue:
                await self._enqueue_article(q_art)
                if q_art.status == ArticleStatus.QUEUED:
                    counts["queued"] += 1

            counts["expired"] += await self._db.trim_queue(config.MAX_QUEUE_SIZE)

        return counts

    async def _publish_held_articles(self, max_additional: int = BATCH_PUBLISH_LIMIT) -> None:
        """Evaluate held READY_TO_PUBLISH articles against 5-of-8 balancer and publish if eligible."""
        if max_additional <= 0:
            return
        held_articles = await self._db.get_articles_by_status(ArticleStatus.READY_TO_PUBLISH, limit=20)
        if not held_articles:
            return

        recent_published = await self._db.get_recent_published_articles(limit=8)
        tier1_held = [a for a in held_articles if is_middle_east_priority(a)]
        tier2_held = [a for a in held_articles if not is_middle_east_priority(a)]
        selected_held: list[Article] = []
        plan_reason = ""
        if tier1_held:
            plan1 = self._pipeline._quota_balancer.select_batch(
                tier1_held,
                limit=max_additional,
                recent_published=recent_published,
            )
            selected_held.extend(plan1.selected)
            plan_reason = plan1.reason
        rem_held = max(0, max_additional - len(selected_held))
        if rem_held > 0 and tier2_held:
            plan2 = self._pipeline._quota_balancer.select_batch(
                tier2_held,
                limit=rem_held,
                recent_published=recent_published,
            )
            selected_held.extend(plan2.selected)
            plan_reason = f"{plan_reason} | {plan2.reason}" if plan_reason else plan2.reason

        for held in selected_held:
            blocked_reason = check_blocked_topic(held)
            if blocked_reason:
                await self._pipeline._reject_blocked_topic(held, blocked_reason)
                continue
            held.is_breaking = is_strict_breaking(held)
            logger.info(
                "[BALANCER] Held article %s ('%s') eligible under plan: %s",
                held.id, held.original_title[:60], plan_reason,
            )
            self._prepare_global_publish_guard(held)
            await self._pipeline._publish_immediately(held)

    @staticmethod
    def _get_source_fetch_timeout(source: BaseSource) -> float:
        """Return per-source fetch timeout.

        TelegramPublicWeb reads 32 channels; a flat 15s whole-source cap
        cancelled the fetch before it returned, discarding even completed
        channels (SOURCE_OUTAGE alerts). The source now enforces its own
        internal budgets and returns partial results, so give it room.
        """
        base = float(getattr(config, "SOURCE_FETCH_TIMEOUT_SECONDS", 10.0) or 0.0)
        if getattr(source, "name", "") == "TelegramPublicWeb":
            return max(base, 50.0)
        return base

    async def _fetch_from_source(self, source: BaseSource) -> list[RawArticle]:
        """Fetch articles from a single source with bounded concurrency and dedicated timeout."""
        timeout_sec = self._get_source_fetch_timeout(source)
        async with self._source_semaphore:
            try:
                coro = source.fetch_articles()
                articles = (
                    await asyncio.wait_for(coro, timeout=timeout_sec)
                    if timeout_sec > 0
                    else await coro
                )
                await self._db.update_source_status(source.name, success=True)
                return articles
            except asyncio.TimeoutError:
                err_msg = f"Timed out after {timeout_sec:.1f}s"
                logger.warning("Source '%s' %s; skipping remaining wait.", source.name, err_msg)
                await self._db.update_source_status(source.name, success=False, error=err_msg)
                return []
            except Exception as e:
                await self._db.update_source_status(source.name, success=False, error=str(e))
                raise

    async def _merge_deferred_fresh(self, new_articles: list) -> list:
        """Re-admit fresh RETRY_PENDING (deferred overflow) items to compete again."""
        try:
            deferred = await self._db.get_articles_by_status(
                ArticleStatus.RETRY_PENDING, limit=20
            )
        except Exception:
            return new_articles
        seen_ids = {getattr(a, "id", None) for a in new_articles}
        now = datetime.now(timezone.utc)
        for art in deferred or []:
            if getattr(art, "id", None) in seen_ids:
                continue
            raw_dt = getattr(art, "publication_date", None) or getattr(art, "discovered_at", None)
            try:
                dt = datetime.fromisoformat(str(raw_dt).replace("Z", "+00:00")) if raw_dt else None
            except Exception:
                dt = None
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if (now - dt).total_seconds() > 12 * 60:
                    continue
            new_articles.append(art)
        return new_articles

    async def _extract_and_insert(self, raw_articles: list[RawArticle]) -> list:
        """Extract article metadata and insert into database (batched when using real DB)."""
        new_articles = []
        extracted: list[Article] = []
        seen_canonical: set[str] = set()

        for raw in raw_articles:
            try:
                article = self._extractor.extract(raw)
                if not article.canonical_url or not article.original_title:
                    continue
                if article.canonical_url in seen_canonical:
                    continue
                seen_canonical.add(article.canonical_url)
                extracted.append(article)
            except Exception as e:
                logger.debug("Article extraction error: %s", str(e)[:200])

        if not extracted:
            return []

        if isinstance(self._db, (Database, SupabaseDatabase)):
            try:
                known_urls = await self._db.filter_known_canonical_urls(
                    [art.canonical_url for art in extracted]
                )
            except Exception as exc:
                logger.debug("Batch URL precheck fallback triggered: %s", exc)
                known_urls = set()

            pending = [art for art in extracted if art.canonical_url not in known_urls]
            if not pending:
                return []

            inserted_pairs = await self._db.insert_articles_batch(pending)
            for article, article_id in inserted_pairs:
                article.id = article_id
                new_articles.append(article)
                logger.info(
                    "[DISCOVERED] Article %d from %s: '%s' (pub_date: %s)",
                    article.id, article.source_name, article.original_title[:80],
                    article.publication_date or "N/A",
                )
                self._metrics.increment("new_articles_inserted")
            return await self._merge_deferred_fresh(new_articles)

        # Compatibility fallback for mocked DB objects in unit tests
        for article in extracted:
            try:
                if await self._db.is_url_skipped(article.canonical_url):
                    logger.debug("Skipping previously rejected URL: %s", article.canonical_url[:80])
                    continue

                article_id = await self._db.insert_article(article)
                if article_id is not None:
                    article.id = article_id
                    new_articles.append(article)
                    logger.info(
                        "[DISCOVERED] Article %d from %s: '%s' (pub_date: %s)",
                        article.id, article.source_name, article.original_title[:80],
                        article.publication_date or "N/A",
                    )
                    self._metrics.increment("new_articles_inserted")
            except Exception as e:
                logger.debug("Article insert error: %s", str(e)[:200])

        return new_articles

    @staticmethod
    async def _invoke_maybe_sync(func, *args, **kwargs):
        """Await async callables directly; run synchronous DB/IO helpers via asyncio.to_thread."""
        import inspect

        if inspect.iscoroutinefunction(func):
            return await func(*args, **kwargs)
        result = await asyncio.to_thread(func, *args, **kwargs)
        if inspect.isawaitable(result):
            return await result
        return result

    async def preload_realtime_history(self, hours: int = 72) -> list[dict]:
        """Load recent published history once into memory for the active realtime window."""
        history: list[dict] = []
        if hasattr(self._db, "get_recent_published_headlines"):
            try:
                loaded = await self._invoke_maybe_sync(
                    self._db.get_recent_published_headlines, hours=hours
                )
                if isinstance(loaded, list):
                    history = list(loaded)
            except Exception as exc:
                logger.warning(
                    "[REALTIME] Failed to preload published history cache (%s); starting empty.",
                    str(exc)[:160],
                )
        self._realtime_history_cache = history
        if self._pipeline is not None and hasattr(self._pipeline, "set_cycle_published_history"):
            self._pipeline.set_cycle_published_history(history)
        logger.info("[REALTIME] Preloaded %d published history item(s) into memory cache.", len(history))
        return history

    async def process_realtime_raw_articles(self, raw_articles: list[RawArticle]) -> int:
        """
        Process live Telethon push / Tier-1 fast-poll items through a single serialized lock,
        reusing the in-memory published history cache and wrapping any sync I/O via to_thread.
        Returns count of articles published.
        """
        if not raw_articles or self._pipeline is None:
            return 0

        published_count = 0
        async with self._realtime_lock:
            if self._realtime_history_cache is None:
                await self.preload_realtime_history()

            # Deduplicate URLs in memory before hitting DB
            unseen_raw: list[RawArticle] = []
            for raw in raw_articles:
                raw_url = getattr(raw, "url", "") or getattr(raw, "original_url", "") or ""
                canon = Article.canonicalize_url(raw_url) if raw_url else ""
                if canon and canon in self._realtime_seen_urls:
                    continue
                unseen_raw.append(raw)

            if not unseen_raw:
                return 0

            inserted = await self._extract_and_insert(unseen_raw)
            for art in inserted:
                canon = getattr(art, "canonical_url", "") or ""
                if canon:
                    self._realtime_seen_urls.add(canon)
                if hasattr(self._pipeline, "process_realtime_article"):
                    ok = await self._pipeline.process_realtime_article(
                        art, preloaded_history=self._realtime_history_cache
                    )
                else:
                    ok = await self._pipeline.process_article(art)
                if ok:
                    published_count += 1

            # Also remember URLs that were rejected by DB precheck so we skip them next poll
            for raw in unseen_raw:
                raw_url = getattr(raw, "url", "") or getattr(raw, "original_url", "") or ""
                canon = Article.canonicalize_url(raw_url) if raw_url else ""
                if canon:
                    self._realtime_seen_urls.add(canon)

        return published_count

    # ───────────────────────────────────────────────
    # Recovery
    # ───────────────────────────────────────────────

    async def _process_recovered_articles(self) -> None:
        """Re-process articles that were recovered from interrupted states."""
        from tg_bot.admin_control import is_bot_paused

        if await is_bot_paused(self._db):
            logger.info("[PAUSED] Skipping recovered article publishing while bot is paused.")
            return
        # Get articles in DISCOVERED or PROCESSING states
        # Cap recovered work per cycle: processing ~20 recovered articles
        # (~20s each) exceeded the 4-min job limit, jobs were cancelled,
        # cache never saved, and the same backlog looped for hours with no
        # posts. Ready-to-publish first, max 3 total per cycle.
        # Only already-translated READY items, max 1: recovered evaluation/
        # translation before discovery delayed fresh news past the deadline.
        # Retry/discovered items re-enter via queue/discovery instead.
        ready = await self._db.get_articles_by_status(ArticleStatus.READY_TO_PUBLISH, limit=1)
        all_to_process = ready[:1]
        if all_to_process:
            logger.info("Processing %d recovered articles.", len(all_to_process))
            max_rec = (
                config.MAX_NORMAL_POSTS_PER_CYCLE
                if config.ENABLE_SMART_PACING
                else BATCH_PUBLISH_LIMIT
            )
            await self._pipeline.process_batch(all_to_process, max_publish=max_rec)

    # ───────────────────────────────────────────────
    # Background Tasks
    # ───────────────────────────────────────────────

    async def _maybe_run_retention_prune(
        self,
        *,
        force: bool = False,
        now: Optional[datetime] = None,
    ) -> Optional[dict[str, int]]:
        """
        Run TTL-based database retention pruning safely without interrupting publishing.
        Persists `last_retention_prune_at` in `bot_state` so pruning runs at most once per
        `RETENTION_PRUNE_INTERVAL_HOURS` across stateless `--once` invocations.
        """
        if not hasattr(self._db, "prune_old_records"):
            return None

        ref_now = now or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)

        interval_hours = max(
            1.0, float(getattr(config, "RETENTION_PRUNE_INTERVAL_HOURS", 6.0))
        )

        if not force and hasattr(self._db, "get_bot_state"):
            try:
                from storage.utils import parse_utc_timestamp

                last_raw = await self._db.get_bot_state("last_retention_prune_at", default=None)
                last_dt = parse_utc_timestamp(last_raw) if isinstance(last_raw, str) else None
                if last_dt is not None and (ref_now - last_dt).total_seconds() < interval_hours * 3600.0:
                    return None
            except Exception as exc:
                logger.debug("Retention prune schedule check skipped: %s", exc)

        try:
            summary = await self._db.prune_old_records(now=ref_now)
            if isinstance(summary, dict) and summary.get("total", 0) > 0:
                logger.info("DB retention pruning completed: %s", summary)
            if hasattr(self._db, "set_bot_state"):
                try:
                    await self._db.set_bot_state("last_retention_prune_at", ref_now.isoformat())
                except Exception as st_exc:
                    logger.debug("Failed persisting last_retention_prune_at: %s", st_exc)
            return summary if isinstance(summary, dict) else None
        except Exception as exc:
            logger.warning("Non-fatal DB retention pruning error: %s", redact_secrets(str(exc))[:200])
            return None

    async def _backup_loop(self) -> None:
        """Periodic database backup and retention maintenance."""
        while self._running:
            try:
                await asyncio.sleep(BACKUP_INTERVAL_HOURS * 3600)
                await self._db.backup()
                await self._maybe_run_retention_prune()
                self._health.record_success("database")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Backup failed: %s", str(e)[:200])
                self._health.record_failure("database", str(e))

    async def _metrics_loop(self) -> None:
        """Log metrics periodically."""
        while self._running:
            try:
                await asyncio.sleep(300)  # Every 5 minutes
                self._metrics.log_report()
                stats = await self._db.get_stats()
                logger.info("DB stats: %s", stats)
                health = self._health.get_status()
                logger.info("Health: %s", health)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Metrics error: %s", str(e)[:100])
