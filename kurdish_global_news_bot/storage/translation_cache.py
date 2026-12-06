"""
Kurdish Global News Bot — SQLite Translation Cache

Persistent async SQLite cache keyed by `(source_text_hash, glossary_version, target_lang, entry_type)`
to avoid re-translating identical strings/articles and cut LLM API latency and cost.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

import aiosqlite

import config

logger = logging.getLogger("storage.translation_cache")

TRANSLATION_CACHE_SCHEMA_SQL = """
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
CREATE INDEX IF NOT EXISTS idx_translation_cache_lookup
    ON translation_cache(source_hash, glossary_version, target_lang, entry_type);
CREATE INDEX IF NOT EXISTS idx_translation_cache_created
    ON translation_cache(created_at);
"""


def _normalize_cache_source(text: str) -> str:
    return " ".join((text or "").split()).strip()


def compute_translation_cache_key(
    source_text: str,
    glossary_version: str,
    target_lang: str = "ckb",
    entry_type: str = "text",
) -> tuple[str, str]:
    """
    Compute deterministic `(cache_key, source_hash)` using SHA-256 over normalized
    source text + glossary version + target language + entry type.
    """
    normalized = _normalize_cache_source(source_text)
    source_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    lang = (target_lang or "ckb").strip().lower()
    gver = (glossary_version or "v1").strip()
    etype = (entry_type or "text").strip().lower()
    cache_key = hashlib.sha256(
        f"{etype}|{lang}|{gver}|{source_hash}".encode("utf-8")
    ).hexdigest()
    return cache_key, source_hash


@dataclass(frozen=True)
class CachedArticleTranslation:
    """Cached article translation payload retrieved from SQLite."""

    title: str
    summary: str
    provider: str = ""
    event_key: str = ""
    event_entities: tuple[str, ...] = ()


class SQLiteTranslationCache:
    """Async SQLite translation cache keyed by source hash + glossary version."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        ttl_hours: Optional[float] = None,
    ) -> None:
        self.db_path: str = str(
            db_path if db_path is not None else getattr(config, "TRANSLATION_CACHE_PATH", config.DATABASE_PATH)
        )
        self.ttl_hours: float = max(
            1.0,
            float(
                ttl_hours
                if ttl_hours is not None
                else getattr(config, "TRANSLATION_CACHE_TTL_HOURS", 168.0)
            ),
        )
        self._conn: Optional[aiosqlite.Connection] = None
        self._lock = asyncio.Lock()
        self.hits: int = 0
        self.misses: int = 0
        self.writes: int = 0

    async def connect(self) -> None:
        """Open SQLite connection and ensure `translation_cache` table exists."""
        async with self._lock:
            await self._ensure_connected_locked()

    async def _ensure_connected_locked(self) -> aiosqlite.Connection:
        if self._conn is not None:
            return self._conn
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self.db_path, timeout=20.0)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA busy_timeout=10000")
        await conn.execute("PRAGMA synchronous=NORMAL")
        await conn.executescript(TRANSLATION_CACHE_SCHEMA_SQL)
        await conn.commit()
        self._conn = conn
        return conn

    async def close(self) -> None:
        """Close the SQLite cache connection cleanly."""
        async with self._lock:
            if self._conn is not None:
                try:
                    await self._conn.close()
                except Exception as exc:
                    logger.debug("Ignoring translation cache close error: %s", exc)
                self._conn = None

    def _is_expired(self, created_at_iso: str) -> bool:
        if not created_at_iso:
            return True
        try:
            created = datetime.fromisoformat(created_at_iso)
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            cutoff = datetime.now(timezone.utc) - timedelta(hours=self.ttl_hours)
            return created < cutoff
        except Exception:
            return False

    async def get_text(
        self,
        source_text: str,
        glossary_version: str,
        target_lang: str = "ckb",
    ) -> Optional[str]:
        """Look up a cached translation for a single text snippet."""
        if not source_text or not source_text.strip():
            return None
        cache_key, _ = compute_translation_cache_key(
            source_text, glossary_version, target_lang=target_lang, entry_type="text"
        )
        try:
            async with self._lock:
                conn = await self._ensure_connected_locked()
                async with conn.execute(
                    "SELECT translated_text, created_at FROM translation_cache WHERE cache_key = ?",
                    (cache_key,),
                ) as cursor:
                    row = await cursor.fetchone()
                if row is None:
                    self.misses += 1
                    return None
                if self._is_expired(str(row["created_at"] or "")):
                    await conn.execute("DELETE FROM translation_cache WHERE cache_key = ?", (cache_key,))
                    await conn.commit()
                    self.misses += 1
                    return None
                now_iso = datetime.now(timezone.utc).isoformat()
                await conn.execute(
                    "UPDATE translation_cache SET hit_count = hit_count + 1, last_accessed_at = ? WHERE cache_key = ?",
                    (now_iso, cache_key),
                )
                await conn.commit()
                self.hits += 1
                return str(row["translated_text"] or "")
        except Exception as exc:
            logger.warning("Translation cache get_text failed: %s", exc)
            return None

    async def set_text(
        self,
        source_text: str,
        translated_text: str,
        glossary_version: str,
        target_lang: str = "ckb",
        provider: str = "",
    ) -> None:
        """Persist a validated translated text snippet in SQLite."""
        if not source_text or not source_text.strip() or not translated_text or not translated_text.strip():
            return
        cache_key, source_hash = compute_translation_cache_key(
            source_text, glossary_version, target_lang=target_lang, entry_type="text"
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            async with self._lock:
                conn = await self._ensure_connected_locked()
                await conn.execute(
                    """
                    INSERT INTO translation_cache (
                        cache_key, source_hash, glossary_version, target_lang, entry_type,
                        translated_title, translated_text, provider, event_key, event_entities,
                        created_at, last_accessed_at, hit_count
                    ) VALUES (?, ?, ?, ?, 'text', '', ?, ?, '', '', ?, ?, 0)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        translated_text = excluded.translated_text,
                        provider = excluded.provider,
                        created_at = excluded.created_at,
                        last_accessed_at = excluded.last_accessed_at
                    """,
                    (
                        cache_key,
                        source_hash,
                        glossary_version,
                        (target_lang or "ckb").strip().lower(),
                        translated_text.strip(),
                        (provider or "").strip(),
                        now_iso,
                        now_iso,
                    ),
                )
                await conn.commit()
                self.writes += 1
        except Exception as exc:
            logger.warning("Translation cache set_text failed: %s", exc)

    @staticmethod
    def _pack_article_source(title: str, summary: str) -> str:
        return f"TITLE:{_normalize_cache_source(title)}\nSUMMARY:{_normalize_cache_source(summary)}"

    async def get_article(
        self,
        title: str,
        summary: str,
        glossary_version: str,
        target_lang: str = "ckb",
    ) -> Optional[CachedArticleTranslation]:
        """Look up a cached `(title, summary)` translation pair."""
        if not title or not title.strip():
            return None
        packed = self._pack_article_source(title, summary)
        cache_key, _ = compute_translation_cache_key(
            packed, glossary_version, target_lang=target_lang, entry_type="article"
        )
        try:
            async with self._lock:
                conn = await self._ensure_connected_locked()
                async with conn.execute(
                    """
                    SELECT translated_title, translated_text, provider, event_key, event_entities, created_at
                    FROM translation_cache WHERE cache_key = ?
                    """,
                    (cache_key,),
                ) as cursor:
                    row = await cursor.fetchone()
                if row is None:
                    self.misses += 1
                    return None
                if self._is_expired(str(row["created_at"] or "")):
                    await conn.execute("DELETE FROM translation_cache WHERE cache_key = ?", (cache_key,))
                    await conn.commit()
                    self.misses += 1
                    return None
                now_iso = datetime.now(timezone.utc).isoformat()
                await conn.execute(
                    "UPDATE translation_cache SET hit_count = hit_count + 1, last_accessed_at = ? WHERE cache_key = ?",
                    (now_iso, cache_key),
                )
                await conn.commit()
                self.hits += 1

                raw_entities = str(row["event_entities"] or "").strip()
                entities: tuple[str, ...] = ()
                if raw_entities:
                    try:
                        parsed = json.loads(raw_entities)
                        if isinstance(parsed, list):
                            entities = tuple(str(e) for e in parsed if str(e).strip())
                    except Exception:
                        entities = ()

                return CachedArticleTranslation(
                    title=str(row["translated_title"] or ""),
                    summary=str(row["translated_text"] or ""),
                    provider=str(row["provider"] or ""),
                    event_key=str(row["event_key"] or ""),
                    event_entities=entities,
                )
        except Exception as exc:
            logger.warning("Translation cache get_article failed: %s", exc)
            return None

    async def set_article(
        self,
        title: str,
        summary: str,
        translated_title: str,
        translated_summary: str,
        glossary_version: str,
        target_lang: str = "ckb",
        provider: str = "",
        event_key: str = "",
        event_entities: Optional[list[str] | tuple[str, ...]] = None,
    ) -> None:
        """Persist a validated `(title, summary)` article translation in SQLite."""
        if not title or not title.strip() or not translated_title or not translated_title.strip():
            return
        packed = self._pack_article_source(title, summary)
        cache_key, source_hash = compute_translation_cache_key(
            packed, glossary_version, target_lang=target_lang, entry_type="article"
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        entities_json = json.dumps(list(event_entities or []), ensure_ascii=False) if event_entities else ""
        try:
            async with self._lock:
                conn = await self._ensure_connected_locked()
                await conn.execute(
                    """
                    INSERT INTO translation_cache (
                        cache_key, source_hash, glossary_version, target_lang, entry_type,
                        translated_title, translated_text, provider, event_key, event_entities,
                        created_at, last_accessed_at, hit_count
                    ) VALUES (?, ?, ?, ?, 'article', ?, ?, ?, ?, ?, ?, ?, 0)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        translated_title = excluded.translated_title,
                        translated_text = excluded.translated_text,
                        provider = excluded.provider,
                        event_key = excluded.event_key,
                        event_entities = excluded.event_entities,
                        created_at = excluded.created_at,
                        last_accessed_at = excluded.last_accessed_at
                    """,
                    (
                        cache_key,
                        source_hash,
                        glossary_version,
                        (target_lang or "ckb").strip().lower(),
                        translated_title.strip(),
                        (translated_summary or "").strip(),
                        (provider or "").strip(),
                        (event_key or "").strip(),
                        entities_json,
                        now_iso,
                        now_iso,
                    ),
                )
                await conn.commit()
                self.writes += 1
        except Exception as exc:
            logger.warning("Translation cache set_article failed: %s", exc)

    async def prune_expired(
        self,
        ttl_days: Optional[int] = None,
        *,
        batch_limit: int = 1000,
        now: Optional[datetime] = None,
    ) -> int:
        """Delete expired rows from `translation_cache` safely. `ttl_days <= 0` disables pruning."""
        if ttl_days is not None:
            if int(ttl_days) <= 0:
                return 0
            cutoff_delta = timedelta(days=int(ttl_days))
        else:
            cfg_days = int(getattr(config, "TRANSLATION_CACHE_TTL_DAYS", 7))
            if cfg_days <= 0:
                return 0
            cutoff_delta = timedelta(days=cfg_days)

        ref_now = now or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        cutoff = (ref_now - cutoff_delta).isoformat()
        cap = max(1, int(batch_limit))

        try:
            async with self._lock:
                conn = await self._ensure_connected_locked()
                cur = await conn.execute(
                    """
                    DELETE FROM translation_cache
                    WHERE cache_key IN (
                        SELECT cache_key FROM translation_cache WHERE created_at < ? LIMIT ?
                    )
                    """,
                    (cutoff, cap),
                )
                await conn.commit()
                return max(0, int(cur.rowcount or 0))
        except Exception as exc:
            logger.warning("Translation cache prune_expired failed: %s", exc)
            return 0

    async def get_stats(self) -> dict[str, int]:
        """Return persistent entry count and hit/miss metrics."""
        entries = 0
        persisted_hits = 0
        try:
            async with self._lock:
                conn = await self._ensure_connected_locked()
                async with conn.execute(
                    "SELECT COUNT(*) AS cnt, COALESCE(SUM(hit_count), 0) AS total_hits FROM translation_cache"
                ) as cursor:
                    row = await cursor.fetchone()
                if row:
                    entries = int(row["cnt"] or 0)
                    persisted_hits = int(row["total_hits"] or 0)
        except Exception as exc:
            logger.warning("Translation cache get_stats failed: %s", exc)
        return {
            "entries": entries,
            "persisted_hits": persisted_hits,
            "session_hits": self.hits,
            "session_misses": self.misses,
            "session_writes": self.writes,
        }
