"""
Kurdish Global News Bot — Bounded Real-Time Telethon Push Listener (`--realtime`)

Supports both:
  - Continuous VPS/PC mode (`--realtime`, default `--duration 0`): runs forever.
  - Bounded GitHub Actions cron mode (`--realtime --duration 270`):
      1. Runs an initial fast catch-up check for any Telegram posts missed during the
         ~20s handoff gap plus one fast RSS/Kurdistan web feed check.
      2. Connects Telethon MTProto and listens to `NewMessage` events in real time
         for `<duration>` seconds (10–20s breaking-news latency).
      3. Flushes/finishes any in-flight publish task cleanly.
      4. Disconnects Telethon and exits with code 0.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
import logging
from typing import Any, Callable, Optional

import config
from sources.telethon_client import (
    _build_telethon_client,
    _is_flood_wait_error,
    get_telethon_credentials,
    is_telethon_configured,
    parse_telethon_channel_messages,
)

logger = logging.getLogger("core.realtime")

DEFAULT_CATCHUP_TIMEOUT_SECONDS = 45.0
DEFAULT_FLUSH_TIMEOUT_SECONDS = 20.0


def _build_channel_lookup(channels: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    """Build lowercased username -> channel config lookup map."""
    lookup: dict[str, dict[str, str]] = {}
    for ch in channels or []:
        uname = str(ch.get("username") or "").strip().lstrip("@").lower()
        if uname:
            lookup[uname] = dict(ch)
    return lookup


def _extract_event_channel_username(event: Any) -> str:
    """Safely extract lowercased channel username from a Telethon NewMessage event."""
    chat = getattr(event, "chat", None)
    if chat is not None:
        uname = getattr(chat, "username", None)
        if isinstance(uname, str) and uname.strip():
            return uname.strip().lstrip("@").lower()
    msg = getattr(event, "message", None)
    if msg is not None:
        m_chat = getattr(msg, "chat", None)
        if m_chat is not None:
            uname = getattr(m_chat, "username", None)
            if isinstance(uname, str) and uname.strip():
                return uname.strip().lstrip("@").lower()
    raw_uname = getattr(event, "username", None)
    if isinstance(raw_uname, str) and raw_uname.strip():
        return raw_uname.strip().lstrip("@").lower()
    return ""


def _build_new_message_event_filter(channel_usernames: list[str]) -> Any:
    """Return `telethon.events.NewMessage(chats=...)` if Telethon is installed, else None."""
    try:
        from telethon import events

        return events.NewMessage(chats=channel_usernames) if channel_usernames else events.NewMessage()
    except Exception:
        return None


class RealtimeListener:
    """
    Telethon real-time push listener with optional bounded `--duration <seconds>` window,
    initial catch-up + fast RSS/Kurdistan check, and clean in-flight task flushing.
    """

    def __init__(
        self,
        *,
        db: Optional[Any] = None,
        publisher: Optional[Any] = None,
        engine: Optional[Any] = None,
        channels: Optional[list[dict[str, str]]] = None,
        client_factory: Optional[Callable[[str, int, str], Any]] = None,
        catchup_timeout: float = DEFAULT_CATCHUP_TIMEOUT_SECONDS,
        flush_timeout: float = DEFAULT_FLUSH_TIMEOUT_SECONDS,
    ) -> None:
        self._db = db
        self._publisher = publisher
        self._engine = engine
        self._channels = list(
            channels if channels is not None else getattr(config, "TELEGRAM_SOURCE_CHANNELS", [])
        )
        self._channel_map = _build_channel_lookup(self._channels)
        self._client_factory = client_factory or _build_telethon_client
        self._catchup_timeout = max(1.0, float(catchup_timeout))
        self._flush_timeout = max(1.0, float(flush_timeout))
        self._stop_event = asyncio.Event()
        self._in_flight: set[asyncio.Task[Any]] = set()
        self._client: Optional[Any] = None
        self._event_handler: Optional[Any] = None
        self._event_filter: Optional[Any] = None
        self._owns_engine = False

    def request_stop(self) -> None:
        """Signal the real-time listener loop to finish gracefully."""
        self._stop_event.set()

    async def _ensure_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        from core.engine import NewsEngine

        engine = NewsEngine()
        if self._db is not None:
            engine._db = self._db
        if self._publisher is not None:
            engine._publisher = self._publisher
        self._engine = engine
        self._owns_engine = True
        return engine

    async def _prepare_live_engine_session(self) -> Any:
        """Initialize a persistent NewsEngine session (DB + publisher + pipeline) kept open during push listening."""
        engine = await self._ensure_engine()
        from core.engine import NewsEngine

        if not isinstance(engine, NewsEngine):
            return engine
        from core.pipeline import ArticlePipeline
        from core.recovery import RecoveryManager
        from monitoring.watchdog import AdminWatchdog
        from storage.migrations import run_migrations

        await engine._connect_db_with_fallback()
        if getattr(engine._db, "conn", None) is not None:
            await run_migrations(engine._db.conn)
        engine._recovery = RecoveryManager(engine._db)
        engine._pipeline = ArticlePipeline(
            db=engine._db,
            publisher=engine._publisher,
            health=engine._health,
            metrics=engine._metrics,
            worker_owner_token=engine._get_worker_owner_token(),
        )
        engine._watchdog = AdminWatchdog(db=engine._db, publisher=engine._publisher)
        for name in ("discovery", "pipeline", "publishing", "translation", "database"):
            engine._health.register_component(name)
        await engine._publisher.initialize()
        if not await engine._publisher.test_connection():
            raise RuntimeError("Telegram channel not accessible.")
        await engine._init_sources()
        db_empty = await engine._db.is_empty()
        engine._pipeline.set_cold_start(db_empty)
        self._owns_engine = True
        return engine

    async def _shutdown_live_engine_session(self) -> None:
        if not self._owns_engine or self._engine is None:
            return
        engine = self._engine
        with suppress(Exception):
            if hasattr(engine, "_sources"):
                for src in list(getattr(engine, "_sources", []) or []):
                    if hasattr(src, "cleanup"):
                        await src.cleanup()
        with suppress(Exception):
            if getattr(engine, "_pipeline", None) is not None and hasattr(engine._pipeline, "cleanup"):
                await engine._pipeline.cleanup()
        with suppress(Exception):
            if getattr(engine, "_publisher", None) is not None and hasattr(engine._publisher, "cleanup"):
                await engine._publisher.cleanup()
        with suppress(Exception):
            if getattr(engine, "_db", None) is not None and hasattr(engine._db, "close"):
                await engine._db.close()

    async def run_startup_catchup_and_web_check(self) -> dict[str, int]:
        """
        Execute one fast catch-up pass for posts missed during handoff plus one fast
        RSS/Kurdistan web feed check (bounded by `catchup_timeout`), keeping DB/publisher
        alive for incoming real-time Telethon `NewMessage` events.
        """
        stats = {"catchup_ran": 0, "rss_checked": 0}
        engine = await self._ensure_engine()

        # Real NewsEngine path: run `_discovery_cycle()` on an open live session
        from core.engine import NewsEngine

        if isinstance(engine, NewsEngine):
            try:
                await asyncio.wait_for(engine._discovery_cycle(), timeout=self._catchup_timeout)
                stats["catchup_ran"] = 1
                stats["rss_checked"] = 1
            except asyncio.TimeoutError:
                logger.warning(
                    "Realtime startup catch-up timed out after %.0fs; continuing to live listener.",
                    self._catchup_timeout,
                )
            except Exception as exc:
                logger.warning("Realtime startup catch-up failed: %s", str(exc)[:180])
            return stats

        # Injectable lightweight engines/mocks in unit tests
        if hasattr(engine, "run_catchup"):
            try:
                await asyncio.wait_for(engine.run_catchup(), timeout=self._catchup_timeout)
                stats["catchup_ran"] = 1
            except Exception as exc:
                logger.warning("Realtime catch-up hook failed: %s", str(exc)[:180])
        if hasattr(engine, "check_web_feeds"):
            try:
                await asyncio.wait_for(engine.check_web_feeds(), timeout=self._catchup_timeout)
                stats["rss_checked"] = 1
            except Exception as exc:
                logger.warning("Realtime RSS/Kurdistan check hook failed: %s", str(exc)[:180])
        if not stats["catchup_ran"] and hasattr(engine, "run_once"):
            try:
                await asyncio.wait_for(engine.run_once(), timeout=self._catchup_timeout)
                stats["catchup_ran"] = 1
                stats["rss_checked"] = 1
            except Exception as exc:
                logger.warning("Realtime startup catch-up failed: %s", str(exc)[:180])
        return stats

    async def handle_new_message(self, event: Any) -> bool:
        """Process a single incoming Telethon `NewMessage` event immediately."""
        msg = getattr(event, "message", None)
        if msg is None:
            return False

        uname = _extract_event_channel_username(event)
        channel_cfg = self._channel_map.get(uname)
        if channel_cfg is None:
            return False

        max_age_hours = max(0.25, float(getattr(config, "MAX_ARTICLE_AGE_MINUTES", 60) or 60) / 60.0)
        raw_articles = parse_telethon_channel_messages(
            [msg],
            channel_cfg,
            max_age_hours=max_age_hours,
        )
        if not raw_articles:
            return False

        engine = await self._ensure_engine()
        if hasattr(engine, "process_realtime_raw_articles"):
            await engine.process_realtime_raw_articles(raw_articles)
            return True

        # Reuse NewsEngine's standard extraction + pipeline path
        pipeline = getattr(engine, "_pipeline", None)
        if pipeline is not None and hasattr(engine, "_extract_and_insert"):
            inserted = await engine._extract_and_insert(raw_articles)
            for art in inserted:
                await pipeline.process_article(art)
            return bool(inserted)
        return False

    def _schedule_event(self, event: Any) -> None:
        task = asyncio.create_task(self.handle_new_message(event))
        self._in_flight.add(task)
        task.add_done_callback(self._in_flight.discard)

    async def _flush_in_flight(self) -> None:
        if not self._in_flight:
            return
        pending = list(self._in_flight)
        logger.info("Flushing %d in-flight realtime publish task(s)...", len(pending))
        done, still_pending = await asyncio.wait(pending, timeout=self._flush_timeout)
        for task in done:
            with suppress(Exception):
                task.result()
        for task in still_pending:
            task.cancel()
        if still_pending:
            with suppress(Exception):
                await asyncio.gather(*still_pending, return_exceptions=True)

    async def run(self, duration: float = 0.0) -> int:
        """
        Run the real-time listener:
          - `duration <= 0`: run continuously until stopped.
          - `duration > 0`: run catch-up + fast RSS/Kurdistan check, listen for `<duration>`
            seconds, flush in-flight publishes, disconnect Telethon cleanly, and return `0`.
        """
        bounded_duration = max(0.0, float(duration or 0.0))
        logger.info(
            "Starting RealtimeListener (duration=%s, monitored_channels=%d)...",
            f"{bounded_duration:.0f}s" if bounded_duration > 0 else "forever",
            len(self._channel_map),
        )

        # 1. Initialize live session & run fast startup catch-up + RSS/Kurdistan check (covers ~20s handoff gap)
        session_prepared = False
        try:
            await self._prepare_live_engine_session()
            session_prepared = True
            await self.run_startup_catchup_and_web_check()
        except Exception as init_exc:
            logger.warning("Realtime engine session initialization failed: %s", str(init_exc)[:180])
            if session_prepared:
                await self._shutdown_live_engine_session()
            return 0

        if not is_telethon_configured():
            logger.warning(
                "Telethon credentials unset (TG_API_ID/TG_API_HASH/TG_SESSION_STRING); "
                "completed startup catch-up and exiting cleanly."
            )
            await self._shutdown_live_engine_session()
            return 0

        api_id, api_hash, session_string = get_telethon_credentials()
        assert api_id is not None

        client = None
        try:
            client = self._client_factory(session_string, api_id, api_hash)
            self._client = client
            await client.connect()

            monitored_usernames = [
                str(ch.get("username") or "").strip().lstrip("@")
                for ch in self._channels
                if str(ch.get("username") or "").strip()
            ]
            event_filter = _build_new_message_event_filter(monitored_usernames)
            self._event_filter = event_filter

            async def _on_new_message(event: Any) -> None:
                self._schedule_event(event)

            self._event_handler = _on_new_message
            if hasattr(client, "add_event_handler"):
                if event_filter is not None:
                    client.add_event_handler(_on_new_message, event_filter)
                else:
                    client.add_event_handler(_on_new_message)

            logger.info("Telethon real-time push listener connected and active.")

            if bounded_duration > 0:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=bounded_duration)
                except asyncio.TimeoutError:
                    logger.info(
                        "Bounded realtime window (%.1fs) elapsed; shutting down cleanly.",
                        bounded_duration,
                    )
            else:
                await self._stop_event.wait()

            return 0
        except KeyboardInterrupt:
            logger.info("RealtimeListener interrupted by user; shutting down cleanly.")
            return 0
        except RuntimeError as exc:
            if "telethon_not_installed" in str(exc):
                logger.warning("telethon package is not installed; exiting realtime mode cleanly.")
                return 0
            logger.warning("RealtimeListener runtime error: %s", str(exc)[:180])
            return 0
        except Exception as exc:
            flood_s = _is_flood_wait_error(exc)
            if flood_s is not None:
                logger.warning("RealtimeListener hit FloodWait (%ds); exiting cleanly.", flood_s)
                return 0
            logger.warning("RealtimeListener error: %s", str(exc)[:180])
            return 0
        finally:
            if client is not None and self._event_handler is not None and hasattr(client, "remove_event_handler"):
                with suppress(Exception):
                    if self._event_filter is not None:
                        client.remove_event_handler(self._event_handler, self._event_filter)
                    else:
                        client.remove_event_handler(self._event_handler)
            await self._flush_in_flight()
            if client is not None and hasattr(client, "disconnect"):
                with suppress(Exception):
                    await client.disconnect()
            self._client = None
            await self._shutdown_live_engine_session()
            logger.info("Telethon real-time listener disconnected cleanly.")
