"""
Kurdish Global News Bot — Database Migrations

Safe schema migration support for database upgrades.
"""

from __future__ import annotations

import logging
from typing import Optional

import aiosqlite

logger = logging.getLogger("migrations")

# Each migration is a tuple of (version, description, sql)
MIGRATIONS: list[tuple[int, str, str]] = [
    (1, "Initial schema", "-- handled by database.py _init_schema"),
    (2, "Add image_url column if missing", """
        ALTER TABLE articles ADD COLUMN image_url TEXT DEFAULT '';
    """),
    (3, "Add country and region columns if missing", """
        ALTER TABLE articles ADD COLUMN country TEXT DEFAULT '';
    """),
    (4, "Add skipped_urls table for persisting low-relevance URL hashes", """
        CREATE TABLE IF NOT EXISTS skipped_urls (
            url_hash TEXT PRIMARY KEY,
            canonical_url TEXT NOT NULL,
            title TEXT DEFAULT '',
            score REAL DEFAULT 0.0,
            reason TEXT DEFAULT '',
            skipped_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_skipped_urls_canonical ON skipped_urls(canonical_url);
    """),
    (5, "Add daily_digests table for duplicate nightly digest protection", """
        CREATE TABLE IF NOT EXISTS daily_digests (
            digest_date TEXT PRIMARY KEY,
            story_count INTEGER DEFAULT 0,
            digest_text TEXT DEFAULT '',
            telegram_message_id INTEGER,
            published_at TEXT NOT NULL
        );
    """),
    (6, "Add event_key column for zero-cost cross-language deduplication", """
        ALTER TABLE articles ADD COLUMN event_key TEXT DEFAULT '';
    """),
    (7, "Add event_entities column for zero-cost cross-language deduplication", """
        ALTER TABLE articles ADD COLUMN event_entities TEXT DEFAULT '';
    """),
    (8, "Add thread_root_message_id column for Live Event Threading", """
        ALTER TABLE articles ADD COLUMN thread_root_message_id INTEGER DEFAULT NULL;
    """),
    (9, "Add is_breaking column for Smart Pacing normal vs breaking tracking", """
        ALTER TABLE articles ADD COLUMN is_breaking INTEGER DEFAULT 0;
    """),
    (10, "Add translation_cache table for glossary-versioned Sorani translation caching", """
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
    """),
    (11, "Add published_events table for Breaking News tiering and Live Post Updating", """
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
            last_updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_published_events_published_at
            ON published_events(published_at);
    """),
    (12, "Add bot_state key-value table for persistent cross-run state", """
        CREATE TABLE IF NOT EXISTS bot_state (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_bot_state_updated_at
            ON bot_state(updated_at);
    """),
    (13, "Add canonical_event_key column and index on published_events for cross-language matching", """
        ALTER TABLE published_events ADD COLUMN canonical_event_key TEXT NOT NULL DEFAULT '';
        CREATE INDEX IF NOT EXISTS idx_published_events_canonical_key
            ON published_events(canonical_event_key);
    """),
    (14, "Add glossary_terms table for dynamic Telegram admin glossary management", """
        CREATE TABLE IF NOT EXISTS glossary_terms (
            term_key TEXT PRIMARY KEY,
            source_term TEXT NOT NULL,
            target_sorani TEXT NOT NULL,
            updated_by TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_glossary_terms_updated_at
            ON glossary_terms(updated_at);
    """),
]


async def get_db_version(conn: aiosqlite.Connection) -> int:
    """Get the current schema version."""
    try:
        async with conn.execute("PRAGMA user_version") as cursor:
            row = await cursor.fetchone()
            return row[0] if row else 0
    except Exception:
        return 0


async def set_db_version(conn: aiosqlite.Connection, version: int) -> None:
    """Set the schema version."""
    await conn.execute(f"PRAGMA user_version = {version}")
    await conn.commit()


async def run_migrations(conn: aiosqlite.Connection) -> None:
    """Run any pending migrations."""
    current_version = await get_db_version(conn)
    logger.info("Current database version: %d", current_version)

    for version, description, sql in MIGRATIONS:
        if version <= current_version:
            continue
        if sql.strip().startswith("--"):
            # Skip placeholder migrations
            await set_db_version(conn, version)
            continue
        try:
            logger.info("Running migration %d: %s", version, description)
            # Check if the column already exists before ALTER TABLE
            if "ADD COLUMN" in sql:
                before_add = sql.split("ADD COLUMN")[0].strip().split()
                table_name = before_add[-1] if before_add else "articles"
                col_name = sql.split("ADD COLUMN")[1].strip().split()[0]
                try:
                    async with conn.execute(f"SELECT {col_name} FROM {table_name} LIMIT 0"):
                        pass
                    logger.info("Column %s.%s already exists, skipping.", table_name, col_name)
                except Exception:
                    await conn.executescript(sql)
            else:
                await conn.executescript(sql)
            await set_db_version(conn, version)
            logger.info("Migration %d completed.", version)
        except Exception as e:
            logger.error("Migration %d failed: %s", version, e)
            # Don't stop on migration failure — the column may already exist
            await set_db_version(conn, version)

    final_version = await get_db_version(conn)
    logger.info("Database version after migrations: %d", final_version)
