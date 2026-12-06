-- ============================================================================
-- Kurdish Global News Bot — Phase 1 Supabase Migration
-- Creates `published_events` and `bot_state` tables idempotently for full
-- SQLite/Supabase behavioral parity across stateless GitHub Actions runs.
-- Safe to run multiple times in the Supabase SQL Editor.
-- ============================================================================

-- 1. Published Events (Breaking News Tiering & Live In-Place Updates)
CREATE TABLE IF NOT EXISTS published_events (
    event_fingerprint TEXT PRIMARY KEY,
    telegram_chat_id TEXT NOT NULL DEFAULT '',
    telegram_message_id BIGINT NOT NULL,
    has_media BOOLEAN NOT NULL DEFAULT TRUE,
    is_breaking BOOLEAN NOT NULL DEFAULT FALSE,
    source_domains JSONB NOT NULL DEFAULT '[]'::jsonb,
    update_count INTEGER NOT NULL DEFAULT 0,
    rendered_text TEXT NOT NULL DEFAULT '',
    published_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_published_events_published_at
    ON published_events (published_at DESC);

CREATE INDEX IF NOT EXISTS idx_published_events_last_updated_at
    ON published_events (last_updated_at DESC);

-- 2. Persistent Bot State (X rotation cursor, 429 cooldown, pause state, retention markers)
CREATE TABLE IF NOT EXISTS bot_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_bot_state_updated_at
    ON bot_state (updated_at DESC);

-- Preserve service_role access while keeping RLS compatible if enabled in production
ALTER TABLE published_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE bot_state ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public'
          AND tablename = 'published_events'
          AND policyname = 'service_role_all_published_events'
    ) THEN
        CREATE POLICY service_role_all_published_events
            ON published_events
            FOR ALL
            TO service_role
            USING (TRUE)
            WITH CHECK (TRUE);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public'
          AND tablename = 'bot_state'
          AND policyname = 'service_role_all_bot_state'
    ) THEN
        CREATE POLICY service_role_all_bot_state
            ON bot_state
            FOR ALL
            TO service_role
            USING (TRUE)
            WITH CHECK (TRUE);
    END IF;
END $$;
