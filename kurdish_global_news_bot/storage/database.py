"""
Kurdish Global News Bot — Database Module

Async SQLite database layer with connection pooling, migrations, and CRUD operations.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import logging
import os
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import aiosqlite

import config
from config import (
    ArticleStatus,
    BACKUP_DIR,
    DATABASE_PATH,
    DEDUP_HISTORY_HOURS,
    MAX_QUEUE_SIZE,
    MAX_QUEUED_ARTICLE_AGE_HOURS,
)
from storage.models import Article, Event, PublishedEvent, Source
from storage.utils import (
    compute_url_hash as _compute_url_hash,
    filter_recent_headlines as _filter_recent_headlines,
    normalize_event_entities as _normalize_event_entities,
    normalize_event_key as _normalize_event_key,
    pack_event_metadata as _pack_event_metadata,
    parse_utc_timestamp as _parse_utc_timestamp_util,
    prioritize_digest_articles as _prioritize_digest_articles,
    select_queue_overflow as _select_queue_overflow,
    split_queued_by_age as _split_queued_by_age,
    unpack_event_metadata as _unpack_event_metadata,
)

logger = logging.getLogger("database")
KURDISTAN_TZ = timezone(timedelta(hours=3))

_ALLOWED_ARTICLE_UPDATE_COLUMNS: frozenset[str] = frozenset({
    "canonical_url",
    "original_url",
    "original_title",
    "normalized_title",
    "translated_title",
    "original_summary",
    "translated_summary",
    "source_name",
    "category",
    "priority",
    "importance_score",
    "publication_date",
    "discovered_at",
    "processed_at",
    "published_at",
    "status",
    "content_hash",
    "event_fingerprint",
    "retry_count",
    "error_message",
    "telegram_message_id",
    "thread_root_message_id",
    "image_url",
    "video_url",
    "country",
    "region",
    "named_entities",
    "event_key",
    "event_entities",
    "is_breaking",
})


def get_kurdistan_date_str(dt: Optional[datetime] = None) -> str:
    """Return current local date string YYYY-MM-DD in Kurdistan time (UTC+3)."""
    ref = dt or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    return ref.astimezone(KURDISTAN_TZ).strftime("%Y-%m-%d")


def _is_serverless_readonly_env() -> bool:
    """Return True when running in a read-only serverless environment like Vercel or AWS Lambda."""
    return bool(
        os.getenv("VERCEL")
        or os.getenv("VERCEL_ENV")
        or os.getenv("AWS_LAMBDA_FUNCTION_NAME")
    )


def _build_temp_sqlite_path(db_path: str | Path) -> Path:
    """Build a writable temporary SQLite path under the system temp directory (`/tmp` on Linux/Vercel)."""
    filename = Path(str(db_path)).name or "news_bot.db"
    if not filename or filename in (".", "..", ":memory:"):
        filename = "news_bot.db"
    return Path(tempfile.gettempdir()) / "kurdish_global_news_bot" / filename


def _is_under_temp_dir(path: Path) -> bool:
    try:
        temp_root = Path(tempfile.gettempdir()).resolve()
        resolved = path.resolve()
        return resolved == temp_root or temp_root in resolved.parents
    except Exception:
        return str(path).startswith("/tmp/")


class Database:
    """Async SQLite database manager."""

    def __init__(self, db_path: str = DATABASE_PATH) -> None:
        self.db_path = str(db_path)
        self._connection: Optional[aiosqlite.Connection] = None
        self._lock = asyncio.Lock()
        self._used_temp_fallback: bool = False

    async def connect(self) -> None:
        """Open database connection and initialize schema (with read-only serverless /tmp fallback)."""
        target_path_str = str(self.db_path)
        if target_path_str != ":memory:":
            target_path = Path(target_path_str)
            if _is_serverless_readonly_env() and not _is_under_temp_dir(target_path):
                fallback_path = _build_temp_sqlite_path(target_path)
                logger.warning(
                    "Read-only serverless environment detected; redirecting SQLite path %s -> %s",
                    target_path_str,
                    fallback_path,
                )
                target_path = fallback_path
                self.db_path = str(target_path)
                self._used_temp_fallback = True

            try:
                target_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                if exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM) and not _is_under_temp_dir(target_path):
                    fallback_path = _build_temp_sqlite_path(target_path)
                    logger.warning(
                        "Read-only filesystem for SQLite path %s (errno=%s); falling back to %s",
                        target_path_str,
                        exc.errno,
                        fallback_path,
                    )
                    fallback_path.parent.mkdir(parents=True, exist_ok=True)
                    target_path = fallback_path
                    self.db_path = str(target_path)
                    self._used_temp_fallback = True
                else:
                    raise

        try:
            self._connection = await aiosqlite.connect(
                self.db_path,
                timeout=30.0,
            )
        except OSError as exc:
            if (
                self.db_path != ":memory:"
                and exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM)
                and not self._used_temp_fallback
            ):
                fallback_path = _build_temp_sqlite_path(self.db_path)
                logger.warning(
                    "Read-only filesystem on SQLite open %s (errno=%s); falling back to %s",
                    self.db_path,
                    exc.errno,
                    fallback_path,
                )
                fallback_path.parent.mkdir(parents=True, exist_ok=True)
                self.db_path = str(fallback_path)
                self._used_temp_fallback = True
                self._connection = await aiosqlite.connect(
                    self.db_path,
                    timeout=30.0,
                )
            else:
                raise

        self._connection.row_factory = aiosqlite.Row
        await self._connection.execute("PRAGMA journal_mode=WAL")
        await self._connection.execute("PRAGMA busy_timeout=10000")
        await self._connection.execute("PRAGMA foreign_keys=ON")
        await self._connection.execute("PRAGMA synchronous=NORMAL")
        await self._init_schema()
        logger.info("Database connected: %s", self.db_path)

    async def close(self) -> None:
        """Close database connection."""
        if self._connection:
            await self._connection.close()
            self._connection = None
            logger.info("Database connection closed.")

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._connection is None:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self._connection

    async def _init_schema(self) -> None:
        """Create tables if they don't exist."""
        await self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                canonical_url TEXT NOT NULL,
                original_url TEXT NOT NULL,
                original_title TEXT NOT NULL DEFAULT '',
                normalized_title TEXT NOT NULL DEFAULT '',
                translated_title TEXT DEFAULT '',
                original_summary TEXT DEFAULT '',
                translated_summary TEXT DEFAULT '',
                source_name TEXT DEFAULT '',
                category TEXT DEFAULT '',
                priority TEXT DEFAULT 'NORMAL',
                importance_score REAL DEFAULT 0.0,
                publication_date TEXT,
                discovered_at TEXT NOT NULL,
                processed_at TEXT,
                published_at TEXT,
                status TEXT NOT NULL DEFAULT 'DISCOVERED',
                content_hash TEXT DEFAULT '',
                event_fingerprint TEXT DEFAULT '',
                retry_count INTEGER DEFAULT 0,
                error_message TEXT DEFAULT '',
                telegram_message_id INTEGER,
                thread_root_message_id INTEGER DEFAULT NULL,
                image_url TEXT DEFAULT '',
                video_url TEXT DEFAULT NULL,
                country TEXT DEFAULT '',
                region TEXT DEFAULT '',
                named_entities TEXT DEFAULT '',
                event_key TEXT DEFAULT '',
                event_entities TEXT DEFAULT '',
                is_breaking INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                source_type TEXT NOT NULL DEFAULT '',
                url TEXT DEFAULT '',
                category TEXT DEFAULT '',
                enabled INTEGER DEFAULT 1,
                last_checked_at TEXT,
                last_success_at TEXT,
                last_error TEXT DEFAULT '',
                consecutive_failures INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_fingerprint TEXT NOT NULL UNIQUE,
                event_title TEXT DEFAULT '',
                first_seen_at TEXT NOT NULL,
                last_updated_at TEXT NOT NULL,
                article_count INTEGER DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS system_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                level TEXT NOT NULL DEFAULT 'INFO',
                component TEXT DEFAULT '',
                message TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS skipped_urls (
                url_hash TEXT PRIMARY KEY,
                canonical_url TEXT NOT NULL,
                title TEXT DEFAULT '',
                score REAL DEFAULT 0.0,
                reason TEXT DEFAULT '',
                skipped_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS daily_digests (
                digest_date TEXT PRIMARY KEY,
                story_count INTEGER DEFAULT 0,
                digest_text TEXT DEFAULT '',
                telegram_message_id INTEGER,
                published_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS translation_cache (
                cache_key TEXT PRIMARY KEY,
                source_hash TEXT NOT NULL,
                glossary_version TEXT NOT NULL,
                target_lang TEXT NOT NULL DEFAULT 'ckb',
                entry_type TEXT NOT NULL DEFAULT 'text',
                translated_title TEXT DEFAULT '',
                translated_text TEXT NOT NULL,
                provider TEXT DEFAULT '',
                event_key TEXT DEFAULT '',
                event_entities TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                last_accessed_at TEXT NOT NULL,
                hit_count INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS published_events (
                event_fingerprint TEXT PRIMARY KEY,
                telegram_chat_id TEXT NOT NULL DEFAULT '',
                telegram_message_id INTEGER NOT NULL,
                has_media INTEGER NOT NULL DEFAULT 1,
                is_breaking INTEGER NOT NULL DEFAULT 0,
                source_domains TEXT NOT NULL DEFAULT '[]',
                update_count INTEGER NOT NULL DEFAULT 0,
                rendered_text TEXT NOT NULL DEFAULT '',
                published_at TEXT NOT NULL,
                last_updated_at TEXT NOT NULL,
                canonical_event_key TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS bot_state (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS glossary_terms (
                term_key TEXT PRIMARY KEY,
                source_term TEXT NOT NULL,
                target_sorani TEXT NOT NULL,
                updated_by TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );

            -- Indexes for performance
            CREATE INDEX IF NOT EXISTS idx_articles_canonical_url ON articles(canonical_url);
            CREATE INDEX IF NOT EXISTS idx_articles_content_hash ON articles(content_hash);
            CREATE INDEX IF NOT EXISTS idx_articles_event_fingerprint ON articles(event_fingerprint);
            CREATE INDEX IF NOT EXISTS idx_articles_status ON articles(status);
            CREATE INDEX IF NOT EXISTS idx_articles_discovered_at ON articles(discovered_at);
            CREATE INDEX IF NOT EXISTS idx_articles_normalized_title ON articles(normalized_title);
            CREATE INDEX IF NOT EXISTS idx_events_fingerprint ON events(event_fingerprint);
            CREATE INDEX IF NOT EXISTS idx_system_logs_timestamp ON system_logs(timestamp);
            CREATE INDEX IF NOT EXISTS idx_skipped_urls_canonical ON skipped_urls(canonical_url);
            CREATE INDEX IF NOT EXISTS idx_translation_cache_lookup
                ON translation_cache(source_hash, glossary_version, target_lang, entry_type);
            CREATE INDEX IF NOT EXISTS idx_translation_cache_created
                ON translation_cache(created_at);
            CREATE INDEX IF NOT EXISTS idx_published_events_published_at
                ON published_events(published_at);
            CREATE INDEX IF NOT EXISTS idx_published_events_canonical_key
                ON published_events(canonical_event_key);
            CREATE INDEX IF NOT EXISTS idx_bot_state_updated_at
                ON bot_state(updated_at);
            CREATE INDEX IF NOT EXISTS idx_glossary_terms_updated_at
                ON glossary_terms(updated_at);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_articles_canonical_url_unique
                ON articles(canonical_url);
        """)
        # Safe lightweight column migrations for pre-existing SQLite databases
        async with self.conn.execute("PRAGMA table_info(articles)") as cursor:
            existing_cols = {row["name"] for row in await cursor.fetchall()}
        if "video_url" not in existing_cols:
            await self.conn.execute("ALTER TABLE articles ADD COLUMN video_url TEXT DEFAULT NULL")
        if "event_key" not in existing_cols:
            await self.conn.execute("ALTER TABLE articles ADD COLUMN event_key TEXT DEFAULT ''")
        if "event_entities" not in existing_cols:
            await self.conn.execute("ALTER TABLE articles ADD COLUMN event_entities TEXT DEFAULT ''")
        if "thread_root_message_id" not in existing_cols:
            await self.conn.execute("ALTER TABLE articles ADD COLUMN thread_root_message_id INTEGER DEFAULT NULL")
        if "is_breaking" not in existing_cols:
            await self.conn.execute("ALTER TABLE articles ADD COLUMN is_breaking INTEGER DEFAULT 0")
        async with self.conn.execute("PRAGMA table_info(published_events)") as pe_cursor:
            pe_cols = {row["name"] for row in await pe_cursor.fetchall()}
        if pe_cols and "canonical_event_key" not in pe_cols:
            await self.conn.execute(
                "ALTER TABLE published_events ADD COLUMN canonical_event_key TEXT NOT NULL DEFAULT ''"
            )
            await self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_published_events_canonical_key ON published_events(canonical_event_key)"
            )
        await self.conn.commit()
        logger.info("Database schema initialized.")

    # ───────────────────────────────────────────────
    # Article CRUD
    # ───────────────────────────────────────────────

    async def insert_article(self, article: Article) -> Optional[int]:
        """Insert a new article. Returns the ID or None if duplicate."""
        ev_key = _normalize_event_key(getattr(article, "event_key", ""))
        ev_entities_list = _normalize_event_entities(getattr(article, "event_entities", []))
        named_entities_val = article.named_entities or _pack_event_metadata(ev_key, ev_entities_list)
        ev_entities_json = json.dumps(ev_entities_list, ensure_ascii=True) if ev_entities_list else ""

        async with self._lock:
            try:
                cursor = await self.conn.execute("""
                    INSERT INTO articles (
                        canonical_url, original_url, original_title, normalized_title,
                        translated_title, original_summary, translated_summary,
                        source_name, category, priority, importance_score,
                        publication_date, discovered_at, processed_at, published_at,
                        status, content_hash, event_fingerprint, retry_count,
                        error_message, telegram_message_id, thread_root_message_id,
                        image_url, video_url,
                        country, region, named_entities, event_key, event_entities,
                        is_breaking
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    article.canonical_url, article.original_url, article.original_title,
                    article.normalized_title, article.translated_title, article.original_summary,
                    article.translated_summary, article.source_name, article.category,
                    article.priority, article.importance_score, article.publication_date,
                    article.discovered_at, article.processed_at, article.published_at,
                    article.status, article.content_hash, article.event_fingerprint,
                    article.retry_count, article.error_message, article.telegram_message_id,
                    article.thread_root_message_id,
                    article.image_url, article.video_url, article.country, article.region,
                    named_entities_val, ev_key, ev_entities_json,
                    int(bool(getattr(article, "is_breaking", False))),
                ))
                await self.conn.commit()
                article.id = cursor.lastrowid
                return article.id
            except aiosqlite.IntegrityError:
                logger.debug("Duplicate article URL: %s", article.canonical_url)
                return None

    async def update_article_status(self, article_id: int, status: str,
                                     error_message: str = "",
                                     **extra_fields: object) -> None:
        """Update an article's status and optional extra fields."""
        normalized_extra = dict(extra_fields)
        if "event_entities" in normalized_extra:
            ents = _normalize_event_entities(normalized_extra["event_entities"])
            normalized_extra["event_entities"] = json.dumps(ents, ensure_ascii=True) if ents else ""
        if "event_key" in normalized_extra:
            normalized_extra["event_key"] = _normalize_event_key(normalized_extra["event_key"])

        async with self._lock:
            sets = ["status = ?", "error_message = ?"]
            vals: list[object] = [status, error_message]
            if status == "PUBLISHED" and "published_at" not in normalized_extra:
                sets.append("published_at = ?")
                vals.append(datetime.now(timezone.utc).isoformat())
            if status in ("PROCESSING", ArticleStatus.QUEUED) and "processed_at" not in normalized_extra:
                sets.append("processed_at = ?")
                vals.append(datetime.now(timezone.utc).isoformat())
            if "is_breaking" in normalized_extra:
                normalized_extra["is_breaking"] = int(bool(normalized_extra["is_breaking"]))
            for key, value in normalized_extra.items():
                if key not in _ALLOWED_ARTICLE_UPDATE_COLUMNS:
                    raise ValueError(f"Unsupported article update column: {key!r}")
                sets.append(f"{key} = ?")
                vals.append(value)
            vals.append(article_id)
            await self.conn.execute(
                f"UPDATE articles SET {', '.join(sets)} WHERE id = ?",
                vals,
            )
            await self.conn.commit()

    async def get_article_by_canonical_url(self, canonical_url: str) -> Optional[Article]:
        """Fetch an article by its canonical URL."""
        normalized_url = Article.canonicalize_url(canonical_url) if canonical_url else ""
        async with self.conn.execute(
            "SELECT * FROM articles WHERE canonical_url = ? OR canonical_url = ?",
            (normalized_url, canonical_url),
        ) as cursor:
            row = await cursor.fetchone()
            return self._row_to_article(row) if row else None

    async def get_articles_by_status(self, status: str, limit: int = 50) -> list[Article]:
        """Fetch articles with a given status."""
        async with self.conn.execute(
            "SELECT * FROM articles WHERE status = ? ORDER BY importance_score DESC LIMIT ?",
            (status, limit),
        ) as cursor:
            rows = await cursor.fetchall()
            return [self._row_to_article(row) for row in rows]

    async def get_recent_content_hashes(self, hours: int = 48, exclude_id: Optional[int] = None) -> set[str]:
        """Get content hashes from recent articles for deduplication."""
        cutoff = datetime.now(timezone.utc).isoformat()
        query = """SELECT content_hash FROM articles
                   WHERE discovered_at >= datetime(?, '-' || ? || ' hours')
                   AND content_hash != ''"""
        params: list[object] = [cutoff, hours]
        if exclude_id is not None:
            query += " AND id != ?"
            params.append(exclude_id)
        async with self.conn.execute(query, params) as cursor:
            rows = await cursor.fetchall()
            return {row["content_hash"] for row in rows}

    async def get_recent_normalized_titles(
        self, hours: int = 48, exclude_id: Optional[int] = None, only_published: bool = False
    ) -> list[tuple[int, str]]:
        """Get normalized titles from recent articles for fuzzy dedup."""
        cutoff = datetime.now(timezone.utc).isoformat()
        query = """SELECT id, normalized_title FROM articles
                   WHERE discovered_at >= datetime(?, '-' || ? || ' hours')
                   AND normalized_title != ''"""
        params: list[object] = [cutoff, hours]
        if only_published:
            query += " AND status = 'PUBLISHED'"
        else:
            query += " AND status NOT IN ('DISCOVERED', 'REJECTED_DUPLICATE', 'FAILED', 'SKIPPED', 'EXPIRED')"
        if exclude_id is not None:
            query += " AND id != ?"
            params.append(exclude_id)
        async with self.conn.execute(query, params) as cursor:
            rows = await cursor.fetchall()
            return [(row["id"], row["normalized_title"]) for row in rows]

    async def get_published_event_fingerprints(self, hours: int = 72) -> set[str]:
        """Get event fingerprints of recently published articles."""
        cutoff = datetime.now(timezone.utc).isoformat()
        async with self.conn.execute(
            """SELECT DISTINCT event_fingerprint FROM articles
               WHERE status = 'PUBLISHED'
               AND published_at >= datetime(?, '-' || ? || ' hours')
               AND event_fingerprint != ''""",
            (cutoff, hours),
        ) as cursor:
            rows = await cursor.fetchall()
            return {row["event_fingerprint"] for row in rows}

    async def is_empty(self) -> bool:
        """Check if articles table is currently empty."""
        async with self.conn.execute("SELECT COUNT(*) AS cnt FROM articles") as cursor:
            row = await cursor.fetchone()
            return bool(row["cnt"] == 0) if row else True

    @staticmethod
    def compute_url_hash(url: str) -> str:
        """Compute deterministic SHA-256 hash of a canonicalized URL."""
        return _compute_url_hash(url)

    async def mark_url_skipped(
        self, url: str, title: str = "", score: float = 0.0, reason: str = ""
    ) -> str:
        """Persist a skipped URL hash in SQLite so it is never re-evaluated."""
        canonical = Article.canonicalize_url(url)
        url_hash = self.compute_url_hash(canonical)
        now = datetime.now(timezone.utc).isoformat()
        async with self._lock:
            await self.conn.execute(
                """INSERT OR REPLACE INTO skipped_urls
                   (url_hash, canonical_url, title, score, reason, skipped_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (url_hash, canonical, title[:300], score, reason[:500], now),
            )
            await self.conn.commit()
        return url_hash

    async def is_url_skipped(self, url: str) -> bool:
        """Check if a URL hash or canonical URL has already been marked as skipped."""
        if not url:
            return False
        canonical = Article.canonicalize_url(url)
        url_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        async with self.conn.execute(
            "SELECT 1 FROM skipped_urls WHERE url_hash = ? LIMIT 1",
            (url_hash,),
        ) as cursor:
            if await cursor.fetchone():
                return True
        async with self.conn.execute(
            "SELECT 1 FROM articles WHERE canonical_url = ? AND status = 'SKIPPED' LIMIT 1",
            (canonical,),
        ) as cursor:
            return (await cursor.fetchone()) is not None

    async def filter_known_canonical_urls(self, canonical_urls: list[str]) -> set[str]:
        """
        Return the subset of `canonical_urls` already present in `articles` or `skipped_urls`
        using batched SQL IN queries instead of per-article roundtrips.
        """
        cleaned: list[str] = []
        hash_to_urls: dict[str, list[str]] = {}
        for raw_url in canonical_urls:
            canon = Article.canonicalize_url(raw_url) if raw_url else ""
            if not canon:
                continue
            cleaned.append(canon)
            u_hash = self.compute_url_hash(canon)
            hash_to_urls.setdefault(u_hash, []).append(canon)
        if not cleaned:
            return set()

        known: set[str] = set()
        unique_hashes = list(hash_to_urls.keys())
        unique_urls = list(dict.fromkeys(cleaned))
        chunk_size = 200

        for idx in range(0, len(unique_hashes), chunk_size):
            chunk = unique_hashes[idx:idx + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            async with self.conn.execute(
                f"SELECT url_hash FROM skipped_urls WHERE url_hash IN ({placeholders})",
                chunk,
            ) as cursor:
                for row in await cursor.fetchall():
                    for matched_url in hash_to_urls.get(row["url_hash"], ()):
                        known.add(matched_url)

        for idx in range(0, len(unique_urls), chunk_size):
            chunk = unique_urls[idx:idx + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            async with self.conn.execute(
                f"SELECT canonical_url FROM articles WHERE canonical_url IN ({placeholders})",
                chunk,
            ) as cursor:
                for row in await cursor.fetchall():
                    if row["canonical_url"]:
                        known.add(row["canonical_url"])

        return known

    async def insert_articles_batch(self, articles: list[Article]) -> list[tuple[Article, int]]:
        """Insert multiple new articles in one transaction; skips duplicates gracefully."""
        inserted: list[tuple[Article, int]] = []
        for article in articles:
            art_id = await self.insert_article(article)
            if art_id is not None:
                article.id = art_id
                inserted.append((article, art_id))
        return inserted

    async def get_recent_published_articles(self, limit: int = 20) -> list[Article]:
        """Fetch the most recently published articles."""
        async with self.conn.execute(
            """SELECT * FROM articles WHERE status = 'PUBLISHED'
               ORDER BY published_at DESC, id DESC LIMIT ?""",
            (limit,),
        ) as cursor:
            rows = await cursor.fetchall()
            return [self._row_to_article(row) for row in rows]

    @staticmethod
    def _parse_utc_timestamp(ts_str: Optional[str]) -> Optional[datetime]:
        """Parse an ISO/RFC timestamp string into a UTC-aware datetime, or None."""
        return _parse_utc_timestamp_util(ts_str)

    async def get_recent_published_headlines(self, hours: int = DEDUP_HISTORY_HOURS) -> list[dict]:
        """
        Fetch id, titles, Kurdish summaries, category, and stored event metadata
        for all PUBLISHED articles from the last `hours` hours (newest first).
        """
        cutoff = datetime.now(timezone.utc) - timedelta(hours=max(1, hours))
        async with self.conn.execute(
            """SELECT id, source_name, original_title, translated_title, translated_summary,
                      original_summary, category, published_at, discovered_at,
                      telegram_message_id, thread_root_message_id,
                      named_entities, event_key, event_entities
               FROM articles WHERE status = 'PUBLISHED'
               ORDER BY published_at DESC, id DESC LIMIT 300"""
        ) as cursor:
            rows = await cursor.fetchall()

        return _filter_recent_headlines([dict(row) for row in rows], cutoff)

    async def get_published_articles_last_24h(self, limit: int = 10) -> list[Article]:
        """
        Fetch published articles from the last 24 hours ordered by importance/relevance
        score descending (prioritizing `kurdistan` + major global/military/tech stories).
        """
        cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
        async with self.conn.execute(
            """SELECT * FROM articles WHERE status = 'PUBLISHED'
               ORDER BY published_at DESC, id DESC LIMIT 150"""
        ) as cursor:
            rows = await cursor.fetchall()

        recent_24h: list[Article] = []
        for row in rows:
            art = self._row_to_article(row)
            dt = self._parse_utc_timestamp(art.published_at or art.discovered_at)
            if dt is not None and dt >= cutoff:
                recent_24h.append(art)

        return _prioritize_digest_articles(recent_24h, limit=limit)

    async def _query_published_counts_last_24h_unlocked(self, now_dt: Optional[datetime] = None) -> tuple[int, int]:
        """Execute published Global & Total counts query on active SQLite connection."""
        ref_now = now_dt or datetime.now(timezone.utc)
        cutoff = ref_now - timedelta(hours=24)
        async with self.conn.execute(
            """SELECT id, canonical_url, region, published_at FROM articles
               WHERE status = 'PUBLISHED' AND published_at IS NOT NULL
               ORDER BY published_at DESC, id DESC"""
        ) as cursor:
            rows = await cursor.fetchall()

        seen_keys: set[str] = set()
        global_count = 0
        total_count = 0

        for row in rows:
            pub_ts = row["published_at"]
            if not pub_ts:
                continue
            dt = self._parse_utc_timestamp(pub_ts)
            if dt is not None and dt >= cutoff:
                raw_canon = str(row["canonical_url"] or "").strip()
                canon = Article.canonicalize_url(raw_canon) if raw_canon else ""
                row_id = row["id"]
                dedup_key = canon or (f"id:{row_id}" if row_id is not None else "")
                if dedup_key:
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                total_count += 1
                reg = str(row["region"] or "").strip().lower()
                if reg == "global":
                    global_count += 1
        return global_count, total_count

    async def get_published_counts_last_24h(self) -> tuple[int, int]:
        """
        Count published articles (global and total) in the rolling 24 hours.
        Fail-closed to MAX_GLOBAL_POSTS_PER_DAY (4), 0 on error to protect 90/10 Middle East ratio.
        Excludes duplicates by canonical_url / id and strictly filters on status = 'PUBLISHED'
        and published_at (never discovered_at). Unbounded by arbitrary limits.
        """
        try:
            return await self._query_published_counts_last_24h_unlocked()
        except Exception as e:
            logger.error("Failed to query published counts last 24h: %s; failing closed.", e)
            return int(getattr(config, "MAX_GLOBAL_POSTS_PER_DAY", 4)), 0

    async def get_global_posts_count_last_24h(self) -> int:
        """
        Count the number of published articles with region == 'global' in the rolling 24 hours.
        Fail-closed to MAX_GLOBAL_POSTS_PER_DAY (4) on error to protect 90/10 Middle East ratio.
        """
        g, _ = await self.get_published_counts_last_24h()
        return g

    async def is_digest_published_for_date(self, digest_date: str) -> bool:
        """Return True if a daily digest has already been recorded for `digest_date` (YYYY-MM-DD)."""
        async with self.conn.execute(
            "SELECT 1 FROM daily_digests WHERE digest_date = ? LIMIT 1",
            (digest_date,),
        ) as cursor:
            return (await cursor.fetchone()) is not None

    async def mark_digest_published(
        self,
        digest_date: str,
        story_count: int,
        digest_text: str,
        telegram_message_id: Optional[int] = None,
    ) -> None:
        """Record a sent daily digest in SQLite so the same day is never duplicated."""
        now = datetime.now(timezone.utc).isoformat()
        async with self._lock:
            await self.conn.execute(
                """INSERT OR REPLACE INTO daily_digests
                   (digest_date, story_count, digest_text, telegram_message_id, published_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (digest_date, story_count, digest_text, telegram_message_id, now),
            )
            await self.conn.commit()

    async def get_last_published_primary_time(
        self, primary_categories: set[str] | list[str]
    ) -> Optional[datetime]:
        """Get the publication timestamp of the most recent primary focus article."""
        if not primary_categories:
            return None
        cats = list(primary_categories)
        placeholders = ",".join("?" for _ in cats)
        query = f"""SELECT published_at FROM articles
                    WHERE status = 'PUBLISHED'
                    AND category IN ({placeholders})
                    AND published_at IS NOT NULL
                    ORDER BY published_at DESC, id DESC LIMIT 1"""
        async with self.conn.execute(query, cats) as cursor:
            row = await cursor.fetchone()
            if row and row["published_at"]:
                try:
                    from dateutil import parser as dateparser
                    dt = dateparser.parse(row["published_at"])
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return dt
                except Exception:
                    return None
        return None

    async def increment_retry(self, article_id: int, error: str) -> int:
        """Increment retry count and return the new count."""
        async with self._lock:
            await self.conn.execute(
                """UPDATE articles SET retry_count = retry_count + 1,
                   status = 'RETRY_PENDING', error_message = ? WHERE id = ?""",
                (error, article_id),
            )
            await self.conn.commit()
            async with self.conn.execute(
                "SELECT retry_count FROM articles WHERE id = ?", (article_id,)
            ) as cursor:
                row = await cursor.fetchone()
                return row["retry_count"] if row else 0

    async def get_retry_pending_articles(self, max_retries: int = 3) -> list[Article]:
        """Fetch articles pending retry."""
        async with self.conn.execute(
            """SELECT * FROM articles WHERE status = 'RETRY_PENDING'
               AND retry_count < ? ORDER BY importance_score DESC""",
            (max_retries,),
        ) as cursor:
            rows = await cursor.fetchall()
            return [self._row_to_article(row) for row in rows]

    async def get_interrupted_articles(self) -> list[Article]:
        """Fetch articles in a processing state (interrupted by crash)."""
        async with self.conn.execute(
            """SELECT * FROM articles WHERE status IN
               ('VALIDATING', 'PROCESSING', 'TRANSLATING', 'READY_TO_PUBLISH', 'PUBLISHING')
               ORDER BY importance_score DESC"""
        ) as cursor:
            rows = await cursor.fetchall()
            return [self._row_to_article(row) for row in rows]

    # ───────────────────────────────────────────────
    # Smart Pacing & Persistent Queue
    # ───────────────────────────────────────────────

    async def get_queued_articles(
        self, max_age_hours: int = MAX_QUEUED_ARTICLE_AGE_HOURS
    ) -> list[Article]:
        """Fetch non-expired QUEUED articles ordered by priority and recency."""
        all_queued = await self.get_articles_by_status(ArticleStatus.QUEUED, limit=200)
        fresh, _ = _split_queued_by_age(all_queued, max_age_hours=max_age_hours)
        return fresh

    async def expire_stale_queued_articles(
        self, max_age_hours: int = MAX_QUEUED_ARTICLE_AGE_HOURS
    ) -> int:
        """Mark QUEUED articles older than `max_age_hours` as EXPIRED and return count."""
        all_queued = await self.get_articles_by_status(ArticleStatus.QUEUED, limit=200)
        _, stale = _split_queued_by_age(all_queued, max_age_hours=max_age_hours)
        expired_count = 0
        for art, age_hours in stale:
            if art.id is None:
                continue
            await self.update_article_status(
                art.id,
                ArticleStatus.EXPIRED,
                error_message=f"Expired from queue (age {age_hours:.1f}h > {max_age_hours}h)",
            )
            expired_count += 1
        return expired_count

    async def trim_queue(self, max_size: int = MAX_QUEUE_SIZE) -> int:
        """Keep top `max_size` highest-priority/freshest QUEUED articles and expire the rest."""
        all_queued = await self.get_articles_by_status(ArticleStatus.QUEUED, limit=200)
        overflow = _select_queue_overflow(all_queued, max_size=max_size)
        trimmed_count = 0
        for art in overflow:
            if art.id is None:
                continue
            await self.update_article_status(
                art.id,
                ArticleStatus.EXPIRED,
                error_message=f"Expired from queue: exceeded MAX_QUEUE_SIZE={max_size}",
            )
            trimmed_count += 1
        return trimmed_count

    async def get_last_normal_published_at(self) -> Optional[datetime]:
        """Return UTC timestamp of the most recent non-breaking PUBLISHED article, or None."""
        async with self.conn.execute(
            """SELECT published_at FROM articles
               WHERE status = 'PUBLISHED'
               AND COALESCE(is_breaking, 0) = 0
               AND published_at IS NOT NULL
               ORDER BY published_at DESC, id DESC LIMIT 20"""
        ) as cursor:
            rows = await cursor.fetchall()
        timestamps = [
            dt
            for row in rows
            if (dt := self._parse_utc_timestamp(row["published_at"])) is not None
        ]
        return max(timestamps) if timestamps else None

    # ───────────────────────────────────────────────
    # Event CRUD
    # ───────────────────────────────────────────────

    async def upsert_event(self, event: Event) -> int:
        """Insert or update an event. Returns the event ID."""
        async with self._lock:
            async with self.conn.execute(
                "SELECT id, article_count FROM events WHERE event_fingerprint = ?",
                (event.event_fingerprint,),
            ) as cursor:
                row = await cursor.fetchone()
            if row:
                await self.conn.execute(
                    """UPDATE events SET last_updated_at = ?, article_count = article_count + 1
                       WHERE id = ?""",
                    (datetime.now(timezone.utc).isoformat(), row["id"]),
                )
                await self.conn.commit()
                return row["id"]
            else:
                cursor = await self.conn.execute(
                    """INSERT INTO events (event_fingerprint, event_title, first_seen_at, last_updated_at)
                       VALUES (?, ?, ?, ?)""",
                    (event.event_fingerprint, event.event_title,
                     event.first_seen_at, event.last_updated_at),
                )
                await self.conn.commit()
                return cursor.lastrowid  # type: ignore

    async def get_event_by_fingerprint(self, fingerprint: str) -> Optional[Event]:
        """Fetch an event by its fingerprint."""
        async with self.conn.execute(
            "SELECT * FROM events WHERE event_fingerprint = ?", (fingerprint,)
        ) as cursor:
            row = await cursor.fetchone()
            if row:
                return Event(
                    id=row["id"],
                    event_fingerprint=row["event_fingerprint"],
                    event_title=row["event_title"],
                    first_seen_at=row["first_seen_at"],
                    last_updated_at=row["last_updated_at"],
                    article_count=row["article_count"],
                )
            return None

    # ───────────────────────────────────────────────
    # Published Events CRUD (Breaking Tiering & Live Updates)
    # ───────────────────────────────────────────────

    @staticmethod
    def _row_to_published_event(row: aiosqlite.Row) -> PublishedEvent:
        raw_domains = str(row["source_domains"] or "[]")
        try:
            parsed = json.loads(raw_domains)
            domains = [str(d).strip().lower() for d in parsed if str(d).strip()] if isinstance(parsed, list) else []
        except Exception:
            domains = []
        row_keys = row.keys()
        return PublishedEvent(
            event_fingerprint=str(row["event_fingerprint"] or ""),
            telegram_chat_id=str(row["telegram_chat_id"] or ""),
            telegram_message_id=int(row["telegram_message_id"]),
            has_media=bool(row["has_media"]),
            is_breaking=bool(row["is_breaking"]),
            source_domains=domains,
            update_count=int(row["update_count"] or 0),
            rendered_text=str(row["rendered_text"] or ""),
            published_at=str(row["published_at"] or ""),
            last_updated_at=str(row["last_updated_at"] or ""),
            canonical_event_key=str(row["canonical_event_key"] or "") if "canonical_event_key" in row_keys else "",
        )

    async def upsert_published_event(self, event: PublishedEvent) -> None:
        """Insert or update a published Telegram event record."""
        if not event.event_fingerprint or not event.telegram_message_id:
            return
        dedup_domains: list[str] = []
        seen: set[str] = set()
        for d in event.source_domains or []:
            clean = str(d).strip().lower()
            if clean and clean not in seen:
                dedup_domains.append(clean)
                seen.add(clean)
        now_iso = datetime.now(timezone.utc).isoformat()
        pub_at = event.published_at or now_iso
        upd_at = event.last_updated_at or now_iso
        canon_key = str(getattr(event, "canonical_event_key", "") or "").strip()
        async with self._lock:
            await self.conn.execute(
                """
                INSERT INTO published_events (
                    event_fingerprint, telegram_chat_id, telegram_message_id,
                    has_media, is_breaking, source_domains, update_count,
                    rendered_text, published_at, last_updated_at, canonical_event_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_fingerprint) DO UPDATE SET
                    telegram_chat_id = excluded.telegram_chat_id,
                    telegram_message_id = excluded.telegram_message_id,
                    has_media = excluded.has_media,
                    is_breaking = excluded.is_breaking,
                    source_domains = excluded.source_domains,
                    update_count = excluded.update_count,
                    rendered_text = excluded.rendered_text,
                    last_updated_at = excluded.last_updated_at,
                    canonical_event_key = CASE
                        WHEN excluded.canonical_event_key != '' THEN excluded.canonical_event_key
                        ELSE published_events.canonical_event_key
                    END
                """,
                (
                    event.event_fingerprint,
                    str(event.telegram_chat_id or ""),
                    int(event.telegram_message_id),
                    1 if event.has_media else 0,
                    1 if event.is_breaking else 0,
                    json.dumps(dedup_domains, ensure_ascii=True),
                    int(event.update_count or 0),
                    str(event.rendered_text or ""),
                    pub_at,
                    upd_at,
                    canon_key,
                ),
            )
            await self.conn.commit()

    async def get_published_event(self, event_fingerprint: str) -> Optional[PublishedEvent]:
        """Fetch a published Telegram event by `event_fingerprint`."""
        if not event_fingerprint:
            return None
        async with self.conn.execute(
            "SELECT * FROM published_events WHERE event_fingerprint = ?",
            (event_fingerprint,),
        ) as cursor:
            row = await cursor.fetchone()
            return self._row_to_published_event(row) if row else None

    async def get_published_event_by_canonical_key(
        self,
        canonical_event_key: str,
        *,
        hours: Optional[float] = None,
    ) -> Optional[PublishedEvent]:
        """Fetch the most recent published Telegram event matching `canonical_event_key`."""
        clean_key = str(canonical_event_key or "").strip()
        if not clean_key:
            return None
        if hours is not None:
            cutoff = (datetime.now(timezone.utc) - timedelta(hours=max(0.0, float(hours)))).isoformat()
            query = (
                "SELECT * FROM published_events "
                "WHERE canonical_event_key = ? AND published_at >= ? "
                "ORDER BY published_at DESC LIMIT 1"
            )
            params: tuple[Any, ...] = (clean_key, cutoff)
        else:
            query = (
                "SELECT * FROM published_events "
                "WHERE canonical_event_key = ? "
                "ORDER BY published_at DESC LIMIT 1"
            )
            params = (clean_key,)
        async with self.conn.execute(query, params) as cursor:
            row = await cursor.fetchone()
            return self._row_to_published_event(row) if row else None

    async def get_recent_published_events(self, hours: float = 2.0) -> list[PublishedEvent]:
        """Fetch published events within the last `hours` hours."""
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=max(0.0, hours))).isoformat()
        async with self.conn.execute(
            "SELECT * FROM published_events WHERE published_at >= ? ORDER BY published_at DESC",
            (cutoff,),
        ) as cursor:
            rows = await cursor.fetchall()
            return [self._row_to_published_event(r) for r in rows]

    async def update_published_event(
        self,
        event_fingerprint: str,
        *,
        telegram_chat_id: Optional[str] = None,
        telegram_message_id: Optional[int] = None,
        has_media: Optional[bool] = None,
        is_breaking: Optional[bool] = None,
        source_domains: Optional[list[str]] = None,
        update_count: Optional[int] = None,
        rendered_text: Optional[str] = None,
        last_updated_at: Optional[str] = None,
    ) -> Optional[PublishedEvent]:
        """Partially update an existing `published_events` row and return the updated record."""
        if not event_fingerprint:
            return None
        from storage.utils import dedupe_source_domains

        async with self._lock:
            async with self.conn.execute(
                "SELECT * FROM published_events WHERE event_fingerprint = ?",
                (event_fingerprint,),
            ) as cursor:
                row = await cursor.fetchone()
            if not row:
                return None

            existing = self._row_to_published_event(row)
            merged_domains = (
                dedupe_source_domains(source_domains)
                if source_domains is not None
                else list(existing.source_domains)
            )
            upd_at = last_updated_at or datetime.now(timezone.utc).isoformat()
            updated = PublishedEvent(
                event_fingerprint=existing.event_fingerprint,
                telegram_chat_id=existing.telegram_chat_id if telegram_chat_id is None else str(telegram_chat_id),
                telegram_message_id=existing.telegram_message_id if telegram_message_id is None else int(telegram_message_id),
                has_media=existing.has_media if has_media is None else bool(has_media),
                is_breaking=existing.is_breaking if is_breaking is None else bool(is_breaking),
                source_domains=merged_domains,
                update_count=existing.update_count if update_count is None else int(update_count),
                rendered_text=existing.rendered_text if rendered_text is None else str(rendered_text),
                published_at=existing.published_at,
                last_updated_at=upd_at,
            )
            await self.conn.execute(
                """
                UPDATE published_events SET
                    telegram_chat_id = ?,
                    telegram_message_id = ?,
                    has_media = ?,
                    is_breaking = ?,
                    source_domains = ?,
                    update_count = ?,
                    rendered_text = ?,
                    last_updated_at = ?
                WHERE event_fingerprint = ?
                """,
                (
                    updated.telegram_chat_id,
                    updated.telegram_message_id,
                    1 if updated.has_media else 0,
                    1 if updated.is_breaking else 0,
                    json.dumps(updated.source_domains, ensure_ascii=True),
                    updated.update_count,
                    updated.rendered_text,
                    updated.last_updated_at,
                    updated.event_fingerprint,
                ),
            )
            await self.conn.commit()
            return updated

    async def prune_published_events(self, older_than_hours: float = 168.0) -> int:
        """Delete `published_events` rows older than `older_than_hours` and return deleted count."""
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=max(0.0, float(older_than_hours)))).isoformat()
        async with self._lock:
            cursor = await self.conn.execute(
                "DELETE FROM published_events WHERE published_at < ?",
                (cutoff,),
            )
            await self.conn.commit()
            return int(cursor.rowcount or 0)

    async def prune_old_records(
        self,
        *,
        system_logs_ttl_days: Optional[int] = None,
        skipped_urls_ttl_days: Optional[int] = None,
        translation_cache_ttl_days: Optional[int] = None,
        batch_limit: int = 1000,
        now: Optional[datetime] = None,
    ) -> dict[str, int]:
        """
        Bounded TTL-based retention pruning for `system_logs`, `skipped_urls`,
        and `translation_cache`. Preserves recent records; TTL <= 0 disables pruning.
        """
        ref_now = now or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)

        logs_ttl = (
            int(getattr(config, "SYSTEM_LOGS_TTL_DAYS", 14))
            if system_logs_ttl_days is None
            else int(system_logs_ttl_days)
        )
        skipped_ttl = (
            int(getattr(config, "SKIPPED_URLS_TTL_DAYS", 7))
            if skipped_urls_ttl_days is None
            else int(skipped_urls_ttl_days)
        )
        cache_ttl = (
            int(getattr(config, "TRANSLATION_CACHE_TTL_DAYS", 7))
            if translation_cache_ttl_days is None
            else int(translation_cache_ttl_days)
        )
        cap = max(1, int(batch_limit))

        deleted_logs = 0
        deleted_skipped = 0
        deleted_cache = 0

        async with self._lock:
            if logs_ttl > 0:
                cutoff_logs = (ref_now - timedelta(days=logs_ttl)).isoformat()
                cur = await self.conn.execute(
                    """
                    DELETE FROM system_logs
                    WHERE id IN (
                        SELECT id FROM system_logs WHERE timestamp < ? LIMIT ?
                    )
                    """,
                    (cutoff_logs, cap),
                )
                deleted_logs = max(0, int(cur.rowcount or 0))

            if skipped_ttl > 0:
                cutoff_skipped = (ref_now - timedelta(days=skipped_ttl)).isoformat()
                cur = await self.conn.execute(
                    """
                    DELETE FROM skipped_urls
                    WHERE url_hash IN (
                        SELECT url_hash FROM skipped_urls WHERE skipped_at < ? LIMIT ?
                    )
                    """,
                    (cutoff_skipped, cap),
                )
                deleted_skipped = max(0, int(cur.rowcount or 0))

            if cache_ttl > 0:
                cutoff_cache = (ref_now - timedelta(days=cache_ttl)).isoformat()
                cur = await self.conn.execute(
                    """
                    DELETE FROM translation_cache
                    WHERE cache_key IN (
                        SELECT cache_key FROM translation_cache WHERE created_at < ? LIMIT ?
                    )
                    """,
                    (cutoff_cache, cap),
                )
                deleted_cache = max(0, int(cur.rowcount or 0))

            await self.conn.commit()

        return {
            "system_logs": deleted_logs,
            "skipped_urls": deleted_skipped,
            "translation_cache": deleted_cache,
            "total": deleted_logs + deleted_skipped + deleted_cache,
        }

    # ───────────────────────────────────────────────
    # Persistent Bot State (Key-Value Store)
    # ───────────────────────────────────────────────

    async def get_bot_state(self, key: str, default: Any = None) -> Any:
        """Read a typed key-value state entry from `bot_state`."""
        clean_key = str(key or "").strip()
        if not clean_key:
            return default
        from storage.utils import decode_bot_state_value

        async with self.conn.execute(
            "SELECT value_json FROM bot_state WHERE key = ?",
            (clean_key,),
        ) as cursor:
            row = await cursor.fetchone()
            if not row:
                return default
            return decode_bot_state_value(row["value_json"], default=default)

    async def set_bot_state(self, key: str, value: Any) -> None:
        """Atomically insert or update a typed key-value state entry in `bot_state`."""
        clean_key = str(key or "").strip()
        if not clean_key:
            raise ValueError("bot_state key must be non-empty.")
        from storage.utils import encode_bot_state_value

        encoded = encode_bot_state_value(value)
        now_iso = datetime.now(timezone.utc).isoformat()
        async with self._lock:
            await self.conn.execute(
                """
                INSERT INTO bot_state (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (clean_key, encoded, now_iso),
            )
            await self.conn.commit()

    async def delete_bot_state(self, key: str) -> bool:
        """Delete a key from `bot_state`. Returns True if a row was removed."""
        clean_key = str(key or "").strip()
        if not clean_key:
            return False
        async with self._lock:
            cursor = await self.conn.execute(
                "DELETE FROM bot_state WHERE key = ?",
                (clean_key,),
            )
            await self.conn.commit()
            return int(cursor.rowcount or 0) > 0

    async def get_bot_states(self, keys: Optional[list[str]] = None) -> dict[str, Any]:
        """Fetch multiple (or all) `bot_state` entries as a typed dictionary."""
        from storage.utils import decode_bot_state_value

        if keys is not None:
            clean_keys = [str(k).strip() for k in keys if str(k or "").strip()]
            if not clean_keys:
                return {}
            placeholders = ",".join("?" for _ in clean_keys)
            async with self.conn.execute(
                f"SELECT key, value_json FROM bot_state WHERE key IN ({placeholders})",
                tuple(clean_keys),
            ) as cursor:
                rows = await cursor.fetchall()
        else:
            async with self.conn.execute("SELECT key, value_json FROM bot_state") as cursor:
                rows = await cursor.fetchall()
        return {
            str(r["key"]): decode_bot_state_value(r["value_json"])
            for r in rows
        }

    # ───────────────────────────────────────────────
    # Dynamic Newsroom Glossary Terms (SQLite)
    # ───────────────────────────────────────────────

    async def upsert_glossary_term(
        self,
        source_term: str,
        target_sorani: str,
        updated_by: str = "",
    ) -> dict[str, str]:
        """Insert or update a custom Sorani glossary term atomically."""
        src = str(source_term or "").strip()
        dst = str(target_sorani or "").strip()
        if not src or not dst:
            raise ValueError("Both source_term and target_sorani must be non-empty.")
        term_key = src.lower()
        now_iso = datetime.now(timezone.utc).isoformat()
        async with self._lock:
            await self.conn.execute(
                """
                INSERT INTO glossary_terms (term_key, source_term, target_sorani, updated_by, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(term_key) DO UPDATE SET
                    source_term = excluded.source_term,
                    target_sorani = excluded.target_sorani,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (term_key, src, dst, str(updated_by or "").strip(), now_iso),
            )
            await self.conn.commit()
        return {
            "term_key": term_key,
            "source_term": src,
            "target_sorani": dst,
            "updated_by": str(updated_by or "").strip(),
            "updated_at": now_iso,
        }

    async def get_glossary_terms(self) -> dict[str, str]:
        """Return all persisted custom glossary terms as `{source_term: target_sorani}`."""
        async with self.conn.execute(
            "SELECT source_term, target_sorani FROM glossary_terms ORDER BY term_key ASC"
        ) as cursor:
            rows = await cursor.fetchall()
        return {
            str(r["source_term"]): str(r["target_sorani"])
            for r in rows
            if r["source_term"] and r["target_sorani"]
        }

    async def delete_glossary_term(self, source_term: str) -> bool:
        """Delete a custom glossary term by case-insensitive key. Returns True if removed."""
        term_key = str(source_term or "").strip().lower()
        if not term_key:
            return False
        async with self._lock:
            cur = await self.conn.execute(
                "DELETE FROM glossary_terms WHERE term_key = ?",
                (term_key,),
            )
            await self.conn.commit()
            return int(cur.rowcount or 0) > 0

    # ───────────────────────────────────────────────
    # Source CRUD
    # ───────────────────────────────────────────────

    async def upsert_source(self, source: Source) -> int:
        """Insert or update a source. Returns the source ID."""
        async with self._lock:
            async with self.conn.execute(
                "SELECT id FROM sources WHERE name = ?", (source.name,)
            ) as cursor:
                row = await cursor.fetchone()
            if row:
                await self.conn.execute(
                    """UPDATE sources SET source_type = ?, url = ?, category = ?, enabled = ?
                       WHERE id = ?""",
                    (source.source_type, source.url, source.category, int(source.enabled), row["id"]),
                )
                await self.conn.commit()
                return row["id"]
            else:
                cursor = await self.conn.execute(
                    """INSERT INTO sources (name, source_type, url, category, enabled)
                       VALUES (?, ?, ?, ?, ?)""",
                    (source.name, source.source_type, source.url, source.category, int(source.enabled)),
                )
                await self.conn.commit()
                return cursor.lastrowid  # type: ignore

    async def update_source_status(self, name: str, success: bool, error: str = "") -> None:
        """Update a source's check status."""
        now = datetime.now(timezone.utc).isoformat()
        async with self._lock:
            if success:
                await self.conn.execute(
                    """UPDATE sources SET last_checked_at = ?, last_success_at = ?,
                       last_error = '', consecutive_failures = 0 WHERE name = ?""",
                    (now, now, name),
                )
            else:
                await self.conn.execute(
                    """UPDATE sources SET last_checked_at = ?, last_error = ?,
                       consecutive_failures = consecutive_failures + 1 WHERE name = ?""",
                    (now, error[:500], name),
                )
            await self.conn.commit()

    # ───────────────────────────────────────────────
    # System Logs
    # ───────────────────────────────────────────────

    async def log_system_event(
        self,
        level: str,
        component: str,
        message: str,
        timestamp: Optional[str] = None,
    ) -> None:
        """Write a system log entry to the database."""
        now = timestamp or datetime.now(timezone.utc).isoformat()
        try:
            async with self._lock:
                await self.conn.execute(
                    """INSERT INTO system_logs (timestamp, level, component, message)
                       VALUES (?, ?, ?, ?)""",
                    (now, level, component, message[:2000]),
                )
                await self.conn.commit()
        except Exception as e:
            logger.error("Failed to write system log: %s", e)

    async def get_recent_system_logs(
        self,
        component: str,
        limit: int = 50,
        hours: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> list[dict]:
        """Fetch recent system_logs entries for a component (newest first)."""
        async with self.conn.execute(
            """SELECT id, timestamp, level, component, message
               FROM system_logs WHERE component = ?
               ORDER BY timestamp DESC, id DESC LIMIT ?""",
            (component, max(1, int(limit))),
        ) as cursor:
            rows = [dict(r) for r in await cursor.fetchall()]

        if hours is not None:
            ref_now = now or datetime.now(timezone.utc)
            if ref_now.tzinfo is None:
                ref_now = ref_now.replace(tzinfo=timezone.utc)
            cutoff = ref_now - timedelta(hours=max(1, int(hours)))
            filtered: list[dict] = []
            for row in rows:
                dt = self._parse_utc_timestamp(row.get("timestamp"))
                if dt is not None and dt >= cutoff:
                    filtered.append(row)
            return filtered
        return rows

    async def get_last_batch_completed_at(self) -> Optional[datetime]:
        """Return UTC timestamp of the most recently completed paced batch, or None."""
        rows = await self.get_recent_system_logs(component="BATCH_COOLDOWN", limit=1)
        if not rows:
            return None
        return self._parse_utc_timestamp(rows[0].get("timestamp"))

    async def record_batch_completed_at(
        self,
        timestamp: Optional[datetime] = None,
        published_count: int = 0,
    ) -> datetime:
        """Persist completion timestamp of a paced batch into existing `system_logs` table."""
        dt = timestamp or datetime.now(timezone.utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        await self.log_system_event(
            level="INFO",
            component="BATCH_COOLDOWN",
            message=f"Batch completed ({int(published_count)} post(s))",
            timestamp=dt.isoformat(),
        )
        return dt

    # ───────────────────────────────────────────────
    # Global Admission Reservations (Concurrency & 90/10 Ratio)
    # ───────────────────────────────────────────────

    # ───────────────────────────────────────────────
    # Global Admission Reservations (SQLite BEGIN IMMEDIATE Atomic Ledger)
    # ───────────────────────────────────────────────

    @asynccontextmanager
    async def _immediate_tx(self):
        """
        Acquire asyncio task lock AND SQLite cross-process BEGIN IMMEDIATE write lock
        before any reads/writes, committing on exit or rolling back explicitly on error.
        """
        async with self._lock:
            if self.conn.in_transaction:
                await self.conn.commit()
            await self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                await self.conn.commit()
            except Exception:
                try:
                    await self.conn.rollback()
                except Exception:
                    pass
                raise

    @staticmethod
    def _build_reservation_payload(
        *,
        reservation_id: str,
        owner_token: Optional[str],
        canonical_url: str,
        url_hash: str,
        article_id: Optional[int],
        batch_id: str,
        state: str,
        lease_seconds: int,
        expires_at: datetime,
        telegram_message_id: Optional[int] = None,
        reason: str = "",
    ) -> str:
        payload = {
            "v": 1,
            "reservation_id": reservation_id,
            "owner_token": owner_token,
            "canonical_url": canonical_url,
            "url_hash": url_hash,
            "article_id": article_id,
            "batch_id": batch_id,
            "state": state,
            "lease_seconds": int(lease_seconds),
            "expires_at": expires_at.isoformat(),
            "telegram_message_id": telegram_message_id,
            "reason": str(reason or "")[:250],
        }
        return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))

    async def _reconstruct_global_reservations_unlocked(
        self,
        now_dt: datetime,
        default_ttl_minutes: int = 15,
    ) -> dict[str, dict[str, Any]]:
        """
        Deterministically fold `GLOBAL_RESERVATION` events from `system_logs` ordered by
        `id ASC` (monotonic identity PK). Supports both versioned JSON v1 and legacy raw URLs.
        """
        lookback_cutoff = now_dt - timedelta(hours=48)
        window_24h = now_dt - timedelta(hours=24)
        async with self.conn.execute(
            """SELECT id, timestamp, level, message FROM system_logs
               WHERE component = 'GLOBAL_RESERVATION'
               ORDER BY id ASC"""
        ) as cursor:
            rows = await cursor.fetchall()

        ledger: dict[str, dict[str, Any]] = {}
        legacy_delta = timedelta(minutes=max(1, int(default_ttl_minutes)))

        for row in rows:
            dt = self._parse_utc_timestamp(row["timestamp"])
            if dt is None or dt < lookback_cutoff:
                continue
            raw_msg = str(row["message"] or "").strip()
            row_lvl = str(row["level"] or "").strip().upper()
            payload: Optional[dict[str, Any]] = None
            if raw_msg.startswith("{"):
                try:
                    parsed = json.loads(raw_msg)
                    if isinstance(parsed, dict):
                        payload = parsed
                except Exception:
                    payload = None

            if payload is not None:
                res_id = str(payload.get("reservation_id") or "").strip()
                if not res_id:
                    res_id = f"legacy_row:{row['id']}"
                owner_tok = str(payload.get("owner_token") or "").strip() or None
                canon_url = str(payload.get("canonical_url") or "").strip()
                u_hash = str(payload.get("url_hash") or "").strip()
                raw_aid = payload.get("article_id")
                art_id = int(raw_aid) if isinstance(raw_aid, int) or (isinstance(raw_aid, str) and raw_aid.isdigit()) else None
                batch_id = str(payload.get("batch_id") or "").strip()
                state = str(payload.get("state") or row_lvl).strip().upper()
                exp_dt = self._parse_utc_timestamp(payload.get("expires_at")) or (dt + legacy_delta)
                lease_sec = int(payload.get("lease_seconds") or 180)
                tg_msg_id = payload.get("telegram_message_id")
                reason = str(payload.get("reason") or "")
                is_legacy = False
            else:
                if not raw_msg:
                    continue
                res_id = f"legacy:{raw_msg}"
                owner_tok = None
                canon_url = raw_msg
                u_hash = ""
                art_id = None
                batch_id = ""
                state = row_lvl
                exp_dt = dt + legacy_delta
                lease_sec = int(legacy_delta.total_seconds())
                tg_msg_id = None
                reason = ""
                is_legacy = True

            prev = ledger.get(res_id)
            reserved_at = prev["reserved_at"] if (prev is not None and prev.get("reserved_at") is not None) else dt
            if prev is None and state == "RESERVED":
                reserved_at = dt

            counts_for_quota = (
                (state in ("RESERVED", "RENEWED") and exp_dt > now_dt and reserved_at >= window_24h)
                or (state in ("PUBLISHING", "AMBIGUOUS") and dt >= window_24h)
            )
            counts_for_batch = bool(batch_id) and (
                (state in ("RESERVED", "RENEWED") and exp_dt > now_dt and reserved_at >= window_24h)
                or (state in ("PUBLISHING", "AMBIGUOUS", "COMMITTED") and dt >= window_24h)
            )

            ledger[res_id] = {
                "reservation_id": res_id,
                "owner_token": owner_tok,
                "canonical_url": canon_url,
                "url_hash": u_hash,
                "article_id": art_id,
                "batch_id": batch_id,
                "state": state,
                "is_legacy": is_legacy,
                "reserved_at": reserved_at,
                "state_at": dt,
                "expires_at": exp_dt,
                "lease_seconds": lease_sec,
                "telegram_message_id": tg_msg_id,
                "reason": reason,
                "counts_for_quota": counts_for_quota,
                "counts_for_batch": counts_for_batch,
            }

        return ledger

    async def get_global_quota_status(
        self,
        max_daily_global: Optional[int] = None,
        ttl_minutes: int = 15,
    ) -> dict[str, Any]:
        """Return current Global published count, total published count, and active reservation state."""
        max_daily = int(
            getattr(config, "MAX_GLOBAL_POSTS_PER_DAY", 4)
            if max_daily_global is None
            else max_daily_global
        )
        now_dt = datetime.now(timezone.utc)
        try:
            g_pub, t_pub = await self._query_published_counts_last_24h_unlocked(now_dt)
            ledger = await self._reconstruct_global_reservations_unlocked(now_dt, default_ttl_minutes=ttl_minutes)
            active_entries = [r for r in ledger.values() if r["counts_for_quota"]]
            return {
                "ok": True,
                "now_utc": now_dt.isoformat(),
                "published_global_24h": g_pub,
                "published_total_24h": t_pub,
                "active_reservations": len(active_entries),
                "ambiguous_reservations": sum(1 for r in active_entries if r["state"] == "AMBIGUOUS"),
                "active_urls": [r["canonical_url"] for r in active_entries if r["canonical_url"]],
                "max_daily_global": max_daily,
            }
        except Exception as e:
            logger.error("Failed querying SQLite quota status: %s; failing closed.", e)
            return {
                "ok": False,
                "published_global_24h": max_daily,
                "published_total_24h": 0,
                "active_reservations": max_daily,
                "ambiguous_reservations": 0,
                "active_urls": [],
                "max_daily_global": max_daily,
                "reason": "sqlite_error_fail_closed",
            }

    async def reserve_global_slot(
        self,
        canonical_url: str,
        owner_token: str,
        reservation_id: Optional[str] = None,
        article_id: Optional[int] = None,
        batch_id: str = "",
        lease_seconds: Optional[int] = None,
        url_hash: str = "",
        max_daily_global: Optional[int] = None,
        max_batch_global: Optional[int] = None,
        enforce_ratio: bool = True,
    ) -> dict[str, Any]:
        """
        Atomically check published 24h counts, active reservations, duplicate identity, caps, and 90/10
        ratio under SQLite `BEGIN IMMEDIATE` across OS processes and reserve a Global slot.
        """
        raw_url = str(canonical_url or "").strip()
        clean_url = Article.canonicalize_url(raw_url) if raw_url else ""
        owner = str(owner_token or "").strip()
        if not owner:
            return {"admitted": False, "state": "REJECTED", "reason": "missing_owner_token"}
        if not clean_url and article_id is None:
            return {"admitted": False, "state": "REJECTED", "reason": "missing_article_identity"}

        res_id = str(reservation_id or "").strip() or str(uuid.uuid4())
        eff_batch = str(batch_id or "").strip()
        eff_hash = url_hash or (_compute_url_hash(clean_url) if clean_url else "")
        eff_lease = max(30, min(900, int(getattr(config, "GLOBAL_RESERVATION_LEASE_SECONDS", 180) if lease_seconds is None else lease_seconds)))
        eff_max_daily = max(0, min(4, int(getattr(config, "MAX_GLOBAL_POSTS_PER_DAY", 4) if max_daily_global is None else max_daily_global)))
        eff_max_batch = max(0, min(1, int(getattr(config, "MAX_GLOBAL_POSTS_PER_BATCH", 1) if max_batch_global is None else max_batch_global)))
        now_dt = datetime.now(timezone.utc)
        exp_dt = now_dt + timedelta(seconds=eff_lease)

        try:
            async with self._immediate_tx():
                ledger = await self._reconstruct_global_reservations_unlocked(now_dt)

                # 1. Idempotent retry by reservation_id
                existing = ledger.get(res_id)
                if existing is not None:
                    if existing["owner_token"] != owner:
                        return {
                            "admitted": False,
                            "state": existing["state"],
                            "reservation_id": res_id,
                            "reason": "reservation_id_owner_mismatch",
                        }
                    if existing["counts_for_quota"]:
                        return {
                            "admitted": True,
                            "state": existing["state"],
                            "reservation_id": res_id,
                            "owner_token": owner,
                            "expires_at": existing["expires_at"].isoformat(),
                            "reason": "idempotent_existing_reservation",
                        }
                    if not (
                        res_id.startswith("legacy_url:")
                        and existing["state"] in ("RELEASED", "EXPIRED")
                    ):
                        return {
                            "admitted": False,
                            "state": existing["state"],
                            "reservation_id": res_id,
                            "reason": f"reservation_not_active_{existing['state'].lower()}",
                        }

                # 2. Check if article already PUBLISHED
                if article_id is not None:
                    async with self.conn.execute(
                        "SELECT 1 FROM articles WHERE id = ? AND status = 'PUBLISHED' LIMIT 1",
                        (article_id,),
                    ) as cur:
                        if await cur.fetchone():
                            return {"admitted": False, "state": "REJECTED", "reason": "article_already_published"}
                if clean_url:
                    async with self.conn.execute(
                        "SELECT 1 FROM articles WHERE (canonical_url = ? OR canonical_url = ?) AND status = 'PUBLISHED' LIMIT 1",
                        (clean_url, raw_url),
                    ) as cur:
                        if await cur.fetchone():
                            return {"admitted": False, "state": "REJECTED", "reason": "article_already_published"}

                # 3. Check duplicate active/publishing/ambiguous reservation by article identity
                for item in ledger.values():
                    if not item["counts_for_quota"]:
                        continue
                    same_url = bool(clean_url and (item["canonical_url"] == clean_url or item["canonical_url"] == raw_url))
                    same_hash = bool(eff_hash and item["url_hash"] == eff_hash)
                    same_aid = bool(article_id is not None and item["article_id"] == article_id)
                    if same_url or same_hash or same_aid:
                        if item["owner_token"] == owner and item["state"] in ("RESERVED", "RENEWED"):
                            return {
                                "admitted": True,
                                "state": item["state"],
                                "reservation_id": item["reservation_id"],
                                "owner_token": owner,
                                "expires_at": item["expires_at"].isoformat(),
                                "reason": "idempotent_existing_article_reservation",
                            }
                        return {
                            "admitted": False,
                            "state": item["state"],
                            "reservation_id": item["reservation_id"],
                            "reason": "duplicate_active_reservation",
                        }

                # 4. Compute rolling 24h published counts and active reservations under BEGIN IMMEDIATE
                g_pub, t_pub = await self._query_published_counts_last_24h_unlocked(now_dt)
                active_other = sum(1 for r in ledger.values() if r["counts_for_quota"])
                batch_used = (
                    sum(1 for r in ledger.values() if r["counts_for_batch"] and r["batch_id"] == eff_batch)
                    if eff_batch else 0
                )

                if eff_batch and batch_used >= eff_max_batch:
                    return {
                        "admitted": False,
                        "state": "REJECTED",
                        "published_global_24h": g_pub,
                        "published_total_24h": t_pub,
                        "active_reservations": active_other,
                        "reason": "batch_global_cap_reached",
                    }

                if g_pub + active_other + 1 > eff_max_daily:
                    return {
                        "admitted": False,
                        "state": "REJECTED",
                        "published_global_24h": g_pub,
                        "published_total_24h": t_pub,
                        "active_reservations": active_other,
                        "reason": "daily_global_cap_reached",
                    }

                if enforce_ratio and (10 * (g_pub + active_other + 1) > (t_pub + active_other + 1)):
                    return {
                        "admitted": False,
                        "state": "REJECTED",
                        "published_global_24h": g_pub,
                        "published_total_24h": t_pub,
                        "active_reservations": active_other,
                        "reason": "rolling_90_10_ratio_not_satisfied",
                    }

                msg = self._build_reservation_payload(
                    reservation_id=res_id,
                    owner_token=owner,
                    canonical_url=clean_url or raw_url,
                    url_hash=eff_hash,
                    article_id=article_id,
                    batch_id=eff_batch,
                    state="RESERVED",
                    lease_seconds=eff_lease,
                    expires_at=exp_dt,
                    reason="admitted",
                )
                await self.conn.execute(
                    """INSERT INTO system_logs (timestamp, level, component, message)
                       VALUES (?, 'RESERVED', 'GLOBAL_RESERVATION', ?)""",
                    (now_dt.isoformat(), msg),
                )
                logger.info(
                    "[GLOBAL RESERVATION] Reserved slot %s for %s (g_24h=%d, active_other=%d)",
                    res_id[:12], (clean_url or raw_url)[:80], g_pub, active_other,
                )
                return {
                    "admitted": True,
                    "state": "RESERVED",
                    "reservation_id": res_id,
                    "owner_token": owner,
                    "expires_at": exp_dt.isoformat(),
                    "published_global_24h": g_pub,
                    "published_total_24h": t_pub,
                    "active_reservations": active_other,
                    "reason": "admitted",
                }
        except Exception as e:
            logger.error("SQLite reserve_global_slot error for %s: %s", clean_url[:80], e)
            return {"admitted": False, "state": "REJECTED", "reason": "sqlite_error_fail_closed"}

    async def renew_global_reservation(
        self,
        reservation_id: str,
        owner_token: str,
        lease_seconds: Optional[int] = None,
    ) -> dict[str, Any]:
        """Extend an active reservation lease under BEGIN IMMEDIATE with owner verification."""
        res_id = str(reservation_id or "").strip()
        owner = str(owner_token or "").strip()
        eff_lease = max(30, min(900, int(getattr(config, "GLOBAL_RESERVATION_LEASE_SECONDS", 180) if lease_seconds is None else lease_seconds)))
        now_dt = datetime.now(timezone.utc)
        exp_dt = now_dt + timedelta(seconds=eff_lease)

        try:
            async with self._immediate_tx():
                ledger = await self._reconstruct_global_reservations_unlocked(now_dt)
                cur = ledger.get(res_id)
                if cur is None:
                    return {"ok": False, "state": "NOT_FOUND", "reason": "reservation_not_found"}
                if cur["owner_token"] != owner:
                    return {"ok": False, "state": cur["state"], "reason": "owner_mismatch"}
                if cur["state"] in ("RESERVED", "RENEWED") and cur["expires_at"] <= now_dt:
                    exp_msg = self._build_reservation_payload(
                        reservation_id=res_id, owner_token=owner, canonical_url=cur["canonical_url"],
                        url_hash=cur["url_hash"], article_id=cur["article_id"], batch_id=cur["batch_id"],
                        state="EXPIRED", lease_seconds=cur["lease_seconds"], expires_at=cur["expires_at"],
                        reason="lease_expired_before_renewal",
                    )
                    await self.conn.execute(
                        "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'EXPIRED', 'GLOBAL_RESERVATION', ?)",
                        (now_dt.isoformat(), exp_msg),
                    )
                    return {"ok": False, "state": "EXPIRED", "reason": "reservation_expired"}
                if cur["state"] not in ("RESERVED", "RENEWED", "PUBLISHING"):
                    return {"ok": False, "state": cur["state"], "reason": f"invalid_state_{cur['state'].lower()}"}

                next_state = "PUBLISHING" if cur["state"] == "PUBLISHING" else "RENEWED"
                msg = self._build_reservation_payload(
                    reservation_id=res_id,
                    owner_token=owner,
                    canonical_url=cur["canonical_url"],
                    url_hash=cur["url_hash"],
                    article_id=cur["article_id"],
                    batch_id=cur["batch_id"],
                    state=next_state,
                    lease_seconds=eff_lease,
                    expires_at=exp_dt,
                    reason="lease_renewed",
                )
                await self.conn.execute(
                    "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, ?, 'GLOBAL_RESERVATION', ?)",
                    (now_dt.isoformat(), next_state, msg),
                )
                return {"ok": True, "state": next_state, "reservation_id": res_id, "expires_at": exp_dt.isoformat(), "reason": "renewed"}
        except Exception as e:
            logger.error("SQLite renew_global_reservation error: %s", e)
            return {"ok": False, "state": "ERROR", "reason": "sqlite_error"}

    async def validate_global_reservation(
        self,
        reservation_id: str,
        owner_token: str,
        check_ratio: bool = True,
        max_daily_global: Optional[int] = None,
    ) -> dict[str, Any]:
        """Validate ownership, active lease, and live rolling 24h 90/10 ratio."""
        res_id = str(reservation_id or "").strip()
        owner = str(owner_token or "").strip()
        eff_max_daily = max(0, min(4, int(getattr(config, "MAX_GLOBAL_POSTS_PER_DAY", 4) if max_daily_global is None else max_daily_global)))
        now_dt = datetime.now(timezone.utc)
        try:
            async with self._immediate_tx():
                ledger = await self._reconstruct_global_reservations_unlocked(now_dt)
                cur = ledger.get(res_id)
                if cur is None:
                    return {"valid": False, "state": "NOT_FOUND", "reason": "reservation_not_found"}
                if cur["owner_token"] != owner:
                    return {"valid": False, "state": cur["state"], "reason": "owner_mismatch"}
                if not cur["counts_for_quota"]:
                    return {"valid": False, "state": cur["state"], "reason": "reservation_inactive_or_expired"}

                g_pub, t_pub = await self._query_published_counts_last_24h_unlocked(now_dt)
                active_other = sum(1 for k, r in ledger.items() if k != res_id and r["counts_for_quota"])
                if check_ratio:
                    if (g_pub + active_other + 1) > eff_max_daily:
                        return {
                            "valid": False, "state": cur["state"],
                            "published_global_24h": g_pub, "published_total_24h": t_pub,
                            "active_reservations_other": active_other,
                            "reason": "daily_global_cap_reached",
                        }
                    if 10 * (g_pub + active_other + 1) > (t_pub + active_other + 1):
                        return {
                            "valid": False, "state": cur["state"],
                            "published_global_24h": g_pub, "published_total_24h": t_pub,
                            "active_reservations_other": active_other,
                            "reason": "rolling_90_10_ratio_not_satisfied",
                        }
                return {
                    "valid": True,
                    "state": cur["state"],
                    "published_global_24h": g_pub,
                    "published_total_24h": t_pub,
                    "active_reservations_other": active_other,
                    "reason": "valid",
                }
        except Exception as e:
            logger.error("SQLite validate_global_reservation error: %s", e)
            return {"valid": False, "state": "ERROR", "reason": "sqlite_error"}

    async def mark_global_publishing(
        self,
        reservation_id: str,
        owner_token: str,
        lease_seconds: Optional[int] = None,
        max_daily_global: Optional[int] = None,
    ) -> dict[str, Any]:
        """Transition RESERVED/RENEWED -> PUBLISHING after revalidating live 24h counts and 90/10 ratio."""
        res_id = str(reservation_id or "").strip()
        owner = str(owner_token or "").strip()
        eff_lease = max(30, min(900, int(getattr(config, "GLOBAL_RESERVATION_LEASE_SECONDS", 180) if lease_seconds is None else lease_seconds)))
        eff_max_daily = max(0, min(4, int(getattr(config, "MAX_GLOBAL_POSTS_PER_DAY", 4) if max_daily_global is None else max_daily_global)))
        now_dt = datetime.now(timezone.utc)
        exp_dt = now_dt + timedelta(seconds=eff_lease)

        try:
            async with self._immediate_tx():
                ledger = await self._reconstruct_global_reservations_unlocked(now_dt)
                cur = ledger.get(res_id)
                if cur is None:
                    return {"ok": False, "admitted": False, "state": "NOT_FOUND", "reason": "reservation_not_found"}
                if cur["owner_token"] != owner:
                    return {"ok": False, "admitted": False, "state": cur["state"], "reason": "owner_mismatch"}
                if cur["state"] == "PUBLISHING":
                    return {"ok": True, "admitted": True, "state": "PUBLISHING", "reservation_id": res_id, "reason": "already_publishing"}
                if cur["state"] in ("RESERVED", "RENEWED") and cur["expires_at"] <= now_dt:
                    exp_msg = self._build_reservation_payload(
                        reservation_id=res_id, owner_token=owner, canonical_url=cur["canonical_url"],
                        url_hash=cur["url_hash"], article_id=cur["article_id"], batch_id=cur["batch_id"],
                        state="EXPIRED", lease_seconds=cur["lease_seconds"], expires_at=cur["expires_at"],
                        reason="lease_expired_before_publish",
                    )
                    await self.conn.execute(
                        "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'EXPIRED', 'GLOBAL_RESERVATION', ?)",
                        (now_dt.isoformat(), exp_msg),
                    )
                    return {"ok": False, "admitted": False, "state": "EXPIRED", "reason": "reservation_expired"}
                if cur["state"] not in ("RESERVED", "RENEWED"):
                    return {"ok": False, "admitted": False, "state": cur["state"], "reason": f"invalid_state_{cur['state'].lower()}"}

                # Ensure article is not already published
                if cur["article_id"] is not None:
                    async with self.conn.execute(
                        "SELECT 1 FROM articles WHERE id = ? AND status = 'PUBLISHED' LIMIT 1",
                        (cur["article_id"],),
                    ) as qcur:
                        if await qcur.fetchone():
                            return {"ok": False, "admitted": False, "state": cur["state"], "reason": "article_already_published"}
                elif cur["canonical_url"]:
                    async with self.conn.execute(
                        "SELECT 1 FROM articles WHERE canonical_url = ? AND status = 'PUBLISHED' LIMIT 1",
                        (cur["canonical_url"],),
                    ) as qcur:
                        if await qcur.fetchone():
                            return {"ok": False, "admitted": False, "state": cur["state"], "reason": "article_already_published"}

                g_pub, t_pub = await self._query_published_counts_last_24h_unlocked(now_dt)
                active_other = sum(1 for k, r in ledger.items() if k != res_id and r["counts_for_quota"])
                if (g_pub + active_other + 1) > eff_max_daily or 10 * (g_pub + active_other + 1) > (t_pub + active_other + 1):
                    rel_msg = self._build_reservation_payload(
                        reservation_id=res_id, owner_token=owner, canonical_url=cur["canonical_url"],
                        url_hash=cur["url_hash"], article_id=cur["article_id"], batch_id=cur["batch_id"],
                        state="RELEASED", lease_seconds=cur["lease_seconds"], expires_at=now_dt,
                        reason="ratio_or_cap_failed_at_publish",
                    )
                    await self.conn.execute(
                        "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'RELEASED', 'GLOBAL_RESERVATION', ?)",
                        (now_dt.isoformat(), rel_msg),
                    )
                    return {
                        "ok": False, "admitted": False, "state": "RELEASED",
                        "published_global_24h": g_pub, "published_total_24h": t_pub,
                        "active_reservations_other": active_other,
                        "reason": "ratio_or_cap_failed_at_publish",
                    }

                pub_msg = self._build_reservation_payload(
                    reservation_id=res_id, owner_token=owner, canonical_url=cur["canonical_url"],
                    url_hash=cur["url_hash"], article_id=cur["article_id"], batch_id=cur["batch_id"],
                    state="PUBLISHING", lease_seconds=eff_lease, expires_at=exp_dt,
                    reason="publishing_started",
                )
                await self.conn.execute(
                    "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'PUBLISHING', 'GLOBAL_RESERVATION', ?)",
                    (now_dt.isoformat(), pub_msg),
                )
                return {
                    "ok": True, "admitted": True, "state": "PUBLISHING",
                    "reservation_id": res_id, "expires_at": exp_dt.isoformat(),
                    "published_global_24h": g_pub, "published_total_24h": t_pub, "reason": "publishing",
                }
        except Exception as e:
            logger.error("SQLite mark_global_publishing error: %s", e)
            return {"ok": False, "admitted": False, "state": "ERROR", "reason": "sqlite_error"}

    async def finalize_global_publication(
        self,
        reservation_id: str,
        owner_token: str,
        article_id: Optional[int],
        telegram_message_id: int,
        thread_root_message_id: Optional[int] = None,
        is_breaking: bool = False,
        published_at: Optional[str] = None,
    ) -> dict[str, Any]:
        """Atomically update `articles` to PUBLISHED AND commit reservation inside one BEGIN IMMEDIATE tx."""
        res_id = str(reservation_id or "").strip()
        owner = str(owner_token or "").strip()
        now_dt = datetime.now(timezone.utc)
        pub_ts = published_at or now_dt.isoformat()

        try:
            async with self._immediate_tx():
                ledger = await self._reconstruct_global_reservations_unlocked(now_dt)
                cur = ledger.get(res_id)
                if cur is None:
                    return {"ok": False, "state": "NOT_FOUND", "reason": "reservation_not_found"}
                if (not cur["is_legacy"] and (not owner or cur["owner_token"] != owner)) or (
                    cur["is_legacy"] and cur["owner_token"] not in (None, owner)
                ):
                    return {"ok": False, "state": cur["state"], "reason": "owner_mismatch"}
                if cur["state"] == "COMMITTED":
                    return {
                        "ok": True, "state": "COMMITTED", "reservation_id": res_id,
                        "article_id": article_id or cur["article_id"],
                        "telegram_message_id": telegram_message_id, "reason": "already_committed",
                    }
                if cur["state"] not in ("PUBLISHING", "AMBIGUOUS", "RESERVED", "RENEWED"):
                    return {"ok": False, "state": cur["state"], "reason": f"invalid_state_{cur['state'].lower()}"}

                target_art_id = article_id if article_id is not None else cur["article_id"]
                if target_art_id is None and cur["canonical_url"]:
                    async with self.conn.execute(
                        "SELECT id FROM articles WHERE canonical_url = ? LIMIT 1",
                        (cur["canonical_url"],),
                    ) as qcur:
                        row = await qcur.fetchone()
                        if row is not None:
                            target_art_id = int(row["id"])

                if target_art_id is not None:
                    await self.conn.execute(
                        """UPDATE articles
                           SET status = ?, published_at = ?, telegram_message_id = ?,
                               thread_root_message_id = ?, is_breaking = ?, error_message = ''
                           WHERE id = ?""",
                        (
                            ArticleStatus.PUBLISHED,
                            pub_ts,
                            int(telegram_message_id),
                            int(thread_root_message_id) if thread_root_message_id is not None else None,
                            int(bool(is_breaking)),
                            int(target_art_id),
                        ),
                    )

                commit_msg = self._build_reservation_payload(
                    reservation_id=res_id, owner_token=cur["owner_token"], canonical_url=cur["canonical_url"],
                    url_hash=cur["url_hash"], article_id=target_art_id, batch_id=cur["batch_id"],
                    state="COMMITTED", lease_seconds=cur["lease_seconds"], expires_at=now_dt,
                    telegram_message_id=int(telegram_message_id), reason="published_and_committed",
                )
                await self.conn.execute(
                    "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'COMMITTED', 'GLOBAL_RESERVATION', ?)",
                    (now_dt.isoformat(), commit_msg),
                )
                return {
                    "ok": True, "state": "COMMITTED", "reservation_id": res_id,
                    "article_id": target_art_id, "telegram_message_id": int(telegram_message_id),
                    "published_at": pub_ts, "reason": "committed",
                }
        except Exception as e:
            logger.error("SQLite finalize_global_publication error: %s", e)
            return {"ok": False, "state": "ERROR", "reason": "sqlite_error"}

    async def release_global_reservation(
        self,
        reservation_id: str,
        owner_token: str,
        reason: str = "definitive_failure",
    ) -> dict[str, Any]:
        """Release an unused or definitively-rejected reservation under BEGIN IMMEDIATE."""
        res_id = str(reservation_id or "").strip()
        owner = str(owner_token or "").strip()
        now_dt = datetime.now(timezone.utc)
        try:
            async with self._immediate_tx():
                ledger = await self._reconstruct_global_reservations_unlocked(now_dt)
                cur = ledger.get(res_id)
                if cur is None:
                    return {"ok": False, "state": "NOT_FOUND", "reason": "reservation_not_found"}
                if cur["owner_token"] != owner:
                    return {"ok": False, "state": cur["state"], "reason": "owner_mismatch"}
                if cur["state"] in ("RELEASED", "EXPIRED"):
                    return {"ok": True, "state": cur["state"], "reason": "already_released"}
                if cur["state"] in ("COMMITTED", "AMBIGUOUS"):
                    return {"ok": False, "state": cur["state"], "reason": f"cannot_release_{cur['state'].lower()}"}

                rel_msg = self._build_reservation_payload(
                    reservation_id=res_id, owner_token=owner, canonical_url=cur["canonical_url"],
                    url_hash=cur["url_hash"], article_id=cur["article_id"], batch_id=cur["batch_id"],
                    state="RELEASED", lease_seconds=cur["lease_seconds"], expires_at=now_dt,
                    reason=reason,
                )
                await self.conn.execute(
                    "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'RELEASED', 'GLOBAL_RESERVATION', ?)",
                    (now_dt.isoformat(), rel_msg),
                )
                return {"ok": True, "state": "RELEASED", "reservation_id": res_id, "reason": "released"}
        except Exception as e:
            logger.error("SQLite release_global_reservation error: %s", e)
            return {"ok": False, "state": "ERROR", "reason": "sqlite_error"}

    async def mark_global_ambiguous(
        self,
        reservation_id: str,
        owner_token: str,
        reason: str = "uncertain_telegram_outcome",
        article_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Mark reservation AMBIGUOUS so quota stays fail-closed until reconciled."""
        res_id = str(reservation_id or "").strip()
        owner = str(owner_token or "").strip()
        now_dt = datetime.now(timezone.utc)
        try:
            async with self._immediate_tx():
                ledger = await self._reconstruct_global_reservations_unlocked(now_dt)
                cur = ledger.get(res_id)
                if cur is None:
                    return {"ok": False, "state": "NOT_FOUND", "reason": "reservation_not_found"}
                if cur["owner_token"] != owner:
                    return {"ok": False, "state": cur["state"], "reason": "owner_mismatch"}
                if cur["state"] == "AMBIGUOUS":
                    return {"ok": True, "state": "AMBIGUOUS", "reason": "already_ambiguous"}
                if cur["state"] == "COMMITTED":
                    return {"ok": False, "state": "COMMITTED", "reason": "already_committed"}

                target_art_id = article_id if article_id is not None else cur["article_id"]
                if target_art_id is not None:
                    await self.conn.execute(
                        "UPDATE articles SET error_message = ? WHERE id = ? AND status != 'PUBLISHED'",
                        (f"AMBIGUOUS [Global Delivery Uncertain]: {reason}"[:500], int(target_art_id)),
                    )

                amb_msg = self._build_reservation_payload(
                    reservation_id=res_id, owner_token=owner, canonical_url=cur["canonical_url"],
                    url_hash=cur["url_hash"], article_id=target_art_id, batch_id=cur["batch_id"],
                    state="AMBIGUOUS", lease_seconds=cur["lease_seconds"], expires_at=now_dt + timedelta(hours=24),
                    reason=reason,
                )
                await self.conn.execute(
                    "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'AMBIGUOUS', 'GLOBAL_RESERVATION', ?)",
                    (now_dt.isoformat(), amb_msg),
                )
                return {"ok": True, "state": "AMBIGUOUS", "reservation_id": res_id, "reason": "marked_ambiguous"}
        except Exception as e:
            logger.error("SQLite mark_global_ambiguous error: %s", e)
            return {"ok": False, "state": "ERROR", "reason": "sqlite_error"}

    async def reconcile_ambiguous_publication(
        self,
        reservation_id: Optional[str] = None,
        owner_token: Optional[str] = None,
        outcome: str = "auto",
        telegram_message_id: Optional[int] = None,
        reason: str = "reconciled",
    ) -> dict[str, Any]:
        """Sweep stale PUBLISHING leases into AMBIGUOUS or finalize/release explicit reconciliation."""
        res_id = str(reservation_id or "").strip() or None
        owner = str(owner_token or "").strip() or None
        eff_outcome = str(outcome or "auto").strip().lower()
        now_dt = datetime.now(timezone.utc)
        window_24h = now_dt - timedelta(hours=24)

        try:
            async with self._immediate_tx():
                ledger = await self._reconstruct_global_reservations_unlocked(now_dt)

                if eff_outcome == "auto":
                    reconciled: list[dict[str, str]] = []
                    ambig_count = 0
                    for cur in ledger.values():
                        if res_id is not None and cur["reservation_id"] != res_id:
                            continue
                        if cur["state"] not in ("PUBLISHING", "AMBIGUOUS") or cur["state_at"] < window_24h:
                            continue

                        art_row = None
                        if cur["article_id"] is not None:
                            async with self.conn.execute(
                                "SELECT id, status FROM articles WHERE id = ? LIMIT 1",
                                (cur["article_id"],),
                            ) as acur:
                                art_row = await acur.fetchone()
                        elif cur["canonical_url"]:
                            async with self.conn.execute(
                                "SELECT id, status FROM articles WHERE canonical_url = ? LIMIT 1",
                                (cur["canonical_url"],),
                            ) as acur:
                                art_row = await acur.fetchone()

                        if art_row is not None and art_row["status"] == ArticleStatus.PUBLISHED:
                            cmsg = self._build_reservation_payload(
                                reservation_id=cur["reservation_id"], owner_token=cur["owner_token"],
                                canonical_url=cur["canonical_url"], url_hash=cur["url_hash"],
                                article_id=int(art_row["id"]), batch_id=cur["batch_id"],
                                state="COMMITTED", lease_seconds=cur["lease_seconds"], expires_at=now_dt,
                                telegram_message_id=cur["telegram_message_id"],
                                reason="auto_reconciled_already_published",
                            )
                            await self.conn.execute(
                                "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'COMMITTED', 'GLOBAL_RESERVATION', ?)",
                                (now_dt.isoformat(), cmsg),
                            )
                            reconciled.append({"reservation_id": cur["reservation_id"], "action": "COMMITTED"})
                        elif cur["state"] == "PUBLISHING" and cur["expires_at"] <= now_dt:
                            amsg = self._build_reservation_payload(
                                reservation_id=cur["reservation_id"], owner_token=cur["owner_token"],
                                canonical_url=cur["canonical_url"], url_hash=cur["url_hash"],
                                article_id=cur["article_id"], batch_id=cur["batch_id"],
                                state="AMBIGUOUS", lease_seconds=cur["lease_seconds"], expires_at=now_dt + timedelta(hours=24),
                                reason="stale_publishing_lease_fail_closed",
                            )
                            await self.conn.execute(
                                "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'AMBIGUOUS', 'GLOBAL_RESERVATION', ?)",
                                (now_dt.isoformat(), amsg),
                            )
                            reconciled.append({"reservation_id": cur["reservation_id"], "action": "AMBIGUOUS"})
                            ambig_count += 1
                        elif cur["state"] == "AMBIGUOUS":
                            ambig_count += 1

                    return {"ok": True, "reconciled": reconciled, "ambiguous_count": ambig_count, "reason": "auto_reconciled"}

                if res_id is None:
                    return {"ok": False, "reason": "reservation_id_required"}
                cur = ledger.get(res_id)
                if cur is None:
                    return {"ok": False, "reason": "reservation_not_found"}
                if cur["owner_token"] is not None and owner != cur["owner_token"]:
                    return {"ok": False, "state": cur["state"], "reason": "owner_mismatch"}

                if eff_outcome == "confirmed_published":
                    if telegram_message_id is None:
                        return {"ok": False, "reason": "telegram_message_id_required"}
                    target_art_id = cur["article_id"]
                    if target_art_id is not None:
                        await self.conn.execute(
                            "UPDATE articles SET status = ?, published_at = ?, telegram_message_id = ?, error_message = '' WHERE id = ?",
                            (ArticleStatus.PUBLISHED, now_dt.isoformat(), int(telegram_message_id), int(target_art_id)),
                        )
                    cmsg = self._build_reservation_payload(
                        reservation_id=res_id, owner_token=cur["owner_token"], canonical_url=cur["canonical_url"],
                        url_hash=cur["url_hash"], article_id=target_art_id, batch_id=cur["batch_id"],
                        state="COMMITTED", lease_seconds=cur["lease_seconds"], expires_at=now_dt,
                        telegram_message_id=int(telegram_message_id), reason=reason,
                    )
                    await self.conn.execute(
                        "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'COMMITTED', 'GLOBAL_RESERVATION', ?)",
                        (now_dt.isoformat(), cmsg),
                    )
                    return {"ok": True, "state": "COMMITTED", "reservation_id": res_id, "reason": "confirmed_published"}
                elif eff_outcome == "confirmed_not_published":
                    rmsg = self._build_reservation_payload(
                        reservation_id=res_id, owner_token=cur["owner_token"], canonical_url=cur["canonical_url"],
                        url_hash=cur["url_hash"], article_id=cur["article_id"], batch_id=cur["batch_id"],
                        state="RELEASED", lease_seconds=cur["lease_seconds"], expires_at=now_dt,
                        reason=reason,
                    )
                    await self.conn.execute(
                        "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'RELEASED', 'GLOBAL_RESERVATION', ?)",
                        (now_dt.isoformat(), rmsg),
                    )
                    return {"ok": True, "state": "RELEASED", "reservation_id": res_id, "reason": "confirmed_not_published"}
                return {"ok": False, "reason": "invalid_outcome"}
        except Exception as e:
            logger.error("SQLite reconcile_ambiguous_publication error: %s", e)
            return {"ok": False, "reconciled": [], "ambiguous_count": 0, "reason": "sqlite_error"}

    async def get_active_global_reservations(self, ttl_minutes: int = 15) -> list[str]:
        """Return canonical URLs currently holding active Global admission reservations."""
        try:
            now_dt = datetime.now(timezone.utc)
            ledger = await self._reconstruct_global_reservations_unlocked(now_dt, default_ttl_minutes=ttl_minutes)
            return [r["canonical_url"] for r in ledger.values() if r["counts_for_quota"] and r["canonical_url"]]
        except Exception as e:
            logger.error("Failed to query active global reservations: %s", e)
            return []

    async def get_active_global_reservations_count(self, ttl_minutes: int = 15) -> int:
        """Return the count of active global admission reservations."""
        active = await self.get_active_global_reservations(ttl_minutes=ttl_minutes)
        return len(active)

    async def reserve_global_admission(
        self,
        canonical_url: str,
        ttl_minutes: int = 15,
        total_published_24h: Optional[int] = None,
    ) -> bool:
        """
        Atomically reserve a Global post slot under SQLite `BEGIN IMMEDIATE`.
        If `total_published_24h` is explicitly provided, also checks the 90/10 ratio.
        """
        clean_url = str(canonical_url or "").strip()
        if not clean_url:
            return False

        # When total_published_24h is explicitly supplied, validate ratio under the same BEGIN IMMEDIATE lock.
        if total_published_24h is not None:
            now_dt = datetime.now(timezone.utc)
            max_daily_g = int(getattr(config, "MAX_GLOBAL_POSTS_PER_DAY", 4))
            try:
                async with self._immediate_tx():
                    g_pub, _ = await self._query_published_counts_last_24h_unlocked(now_dt)
                    ledger = await self._reconstruct_global_reservations_unlocked(now_dt, default_ttl_minutes=ttl_minutes)
                    active_urls = [r["canonical_url"] for r in ledger.values() if r["counts_for_quota"]]
                    if clean_url in active_urls:
                        return True
                    if len(active_urls) + g_pub >= max_daily_g:
                        return False
                    proj_g = g_pub + len(active_urls) + 1
                    proj_t = int(total_published_24h) + len(active_urls) + 1
                    if 10 * proj_g > proj_t:
                        return False
                    msg = self._build_reservation_payload(
                        reservation_id=f"legacy_url:{clean_url}",
                        owner_token=f"legacy_caller:{clean_url}",
                        canonical_url=clean_url,
                        url_hash=_compute_url_hash(clean_url),
                        article_id=None,
                        batch_id="",
                        state="RESERVED",
                        lease_seconds=max(60, int(ttl_minutes) * 60),
                        expires_at=now_dt + timedelta(minutes=max(1, int(ttl_minutes))),
                        reason="admitted_legacy",
                    )
                    await self.conn.execute(
                        "INSERT INTO system_logs (timestamp, level, component, message) VALUES (?, 'RESERVED', 'GLOBAL_RESERVATION', ?)",
                        (now_dt.isoformat(), msg),
                    )
                    return True
            except Exception as e:
                logger.error("Failed legacy ratio reservation for %s: %s", clean_url, e)
                return False

        res = await self.reserve_global_slot(
            canonical_url=clean_url,
            owner_token=f"legacy_caller:{clean_url}",
            reservation_id=f"legacy_url:{clean_url}",
            lease_seconds=max(60, int(ttl_minutes) * 60),
            enforce_ratio=False,
        )
        return bool(res.get("admitted"))

    async def release_global_admission(self, canonical_url: str) -> None:
        """Release an active global admission reservation under BEGIN IMMEDIATE."""
        clean_url = str(canonical_url or "").strip()
        if not clean_url:
            return
        await self.release_global_reservation(
            reservation_id=f"legacy_url:{clean_url}",
            owner_token=f"legacy_caller:{clean_url}",
            reason="legacy_release",
        )

    async def commit_global_admission(self, canonical_url: str) -> None:
        """Mark a global reservation as committed under BEGIN IMMEDIATE."""
        clean_url = str(canonical_url or "").strip()
        if not clean_url:
            return
        await self.finalize_global_publication(
            reservation_id=f"legacy_url:{clean_url}",
            owner_token=f"legacy_caller:{clean_url}",
            article_id=None,
            telegram_message_id=0,
        )

    async def get_sources_status(self) -> list[dict]:
        """Return enabled sources and their failure counters for watchdog health monitoring."""
        async with self.conn.execute(
            """SELECT name, source_type, enabled, consecutive_failures,
                      last_error, last_checked_at, last_success_at
               FROM sources WHERE COALESCE(enabled, 1) = 1
               ORDER BY consecutive_failures DESC, name ASC"""
        ) as cursor:
            return [dict(r) for r in await cursor.fetchall()]

    async def get_watchdog_article_metrics(
        self,
        hours: int = 24,
        now: Optional[datetime] = None,
    ) -> dict[str, object]:
        """Compute 24h article metrics, backlog count, and last published time for watchdog."""
        ref_now = now or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        cutoff = ref_now - timedelta(hours=max(1, int(hours)))

        async with self.conn.execute(
            """SELECT * FROM articles WHERE status = 'PUBLISHED'
               ORDER BY published_at DESC, id DESC LIMIT 300"""
        ) as cursor:
            pub_rows = await cursor.fetchall()

        published_recent: list[Article] = []
        all_pub_timestamps: list[datetime] = []
        for row in pub_rows:
            art = self._row_to_article(row)
            dt = self._parse_utc_timestamp(art.published_at or art.discovered_at)
            if dt is not None:
                all_pub_timestamps.append(dt)
                if dt >= cutoff:
                    published_recent.append(art)

        last_published_at = max(all_pub_timestamps) if all_pub_timestamps else None

        async with self.conn.execute(
            """SELECT status, discovered_at FROM articles
               WHERE status IN ('REJECTED_DUPLICATE', 'SKIPPED')
               ORDER BY id DESC LIMIT 1000"""
        ) as cursor:
            eff_rows = await cursor.fetchall()

        duplicates_recent = 0
        skipped_recent = 0
        for row in eff_rows:
            dt = self._parse_utc_timestamp(row["discovered_at"])
            if dt is None or dt >= cutoff:
                if row["status"] == ArticleStatus.REJECTED_DUPLICATE:
                    duplicates_recent += 1
                elif row["status"] == ArticleStatus.SKIPPED:
                    skipped_recent += 1

        stats = await self.get_stats()
        return {
            "published_articles": published_recent,
            "duplicates_count": duplicates_recent,
            "skipped_count": skipped_recent,
            "queued_count": int(stats.get(ArticleStatus.QUEUED, 0)),
            "total_articles": int(stats.get("total", 0)),
            "last_published_at": last_published_at,
        }

    # ───────────────────────────────────────────────
    # Statistics
    # ───────────────────────────────────────────────

    async def get_stats(self) -> dict[str, int]:
        """Get article counts by status."""
        stats: dict[str, int] = {}
        async with self.conn.execute(
            "SELECT status, COUNT(*) as cnt FROM articles GROUP BY status"
        ) as cursor:
            rows = await cursor.fetchall()
            for row in rows:
                stats[row["status"]] = row["cnt"]
        async with self.conn.execute("SELECT COUNT(*) as cnt FROM articles") as cursor:
            row = await cursor.fetchone()
            stats["total"] = row["cnt"] if row else 0
        return stats

    # ───────────────────────────────────────────────
    # Backup
    # ───────────────────────────────────────────────

    async def backup(self) -> str:
        """Create a database backup. Returns the backup path."""
        backup_dir = Path(BACKUP_DIR)
        backup_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"news_bot_backup_{timestamp}.db"

        # Use SQLite backup API via a sync copy (safe with WAL mode)
        await self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        await asyncio.to_thread(shutil.copy2, self.db_path, str(backup_path))
        logger.info("Database backed up to: %s", backup_path)
        return str(backup_path)

    # ───────────────────────────────────────────────
    # Helpers
    # ───────────────────────────────────────────────

    @staticmethod
    def _row_to_article(row: aiosqlite.Row) -> Article:
        """Convert a database row to an Article object."""
        row_keys = set(row.keys())
        ev_key, ev_entities = _unpack_event_metadata(
            row["named_entities"] if "named_entities" in row_keys else "",
            row["event_key"] if "event_key" in row_keys else "",
            row["event_entities"] if "event_entities" in row_keys else None,
        )
        thread_root_val = (
            row["thread_root_message_id"]
            if "thread_root_message_id" in row_keys
            else None
        )
        return Article(
            id=row["id"],
            canonical_url=row["canonical_url"],
            original_url=row["original_url"],
            original_title=row["original_title"],
            normalized_title=row["normalized_title"],
            translated_title=row["translated_title"],
            original_summary=row["original_summary"] or "",
            translated_summary=row["translated_summary"] or "",
            source_name=row["source_name"],
            category=row["category"],
            priority=row["priority"],
            importance_score=row["importance_score"],
            publication_date=row["publication_date"],
            discovered_at=row["discovered_at"],
            processed_at=row["processed_at"],
            published_at=row["published_at"],
            status=row["status"],
            content_hash=row["content_hash"],
            event_fingerprint=row["event_fingerprint"],
            retry_count=row["retry_count"],
            error_message=row["error_message"] or "",
            telegram_message_id=row["telegram_message_id"],
            thread_root_message_id=thread_root_val,
            image_url=row["image_url"] or "",
            video_url=(row["video_url"] or None) if "video_url" in row_keys else None,
            country=row["country"] or "",
            region=row["region"] or "",
            named_entities=row["named_entities"] or "",
            event_key=ev_key,
            event_entities=ev_entities,
            is_breaking=bool(row["is_breaking"]) if "is_breaking" in row_keys else False,
            is_thread_update=(thread_root_val is not None),
        )
