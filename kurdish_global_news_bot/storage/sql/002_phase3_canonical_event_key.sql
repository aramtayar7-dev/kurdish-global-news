-- ============================================================================
-- Kurdish Global News Bot — Phase 3 Supabase Migration
-- Adds `canonical_event_key` column & index on `published_events` for
-- cross-language (English / Arabic / Sorani Kurdish) event corroboration.
-- Safe to run multiple times in the Supabase SQL Editor.
-- ============================================================================

ALTER TABLE published_events
    ADD COLUMN IF NOT EXISTS canonical_event_key TEXT NOT NULL DEFAULT '';

CREATE INDEX IF NOT EXISTS idx_published_events_canonical_key
    ON published_events (canonical_event_key);
