-- ============================================================================
-- Kurdish Global News Bot — Phase 4 Supabase Migration
-- Creates `glossary_terms` table idempotently for persistent dynamic
-- Sorani glossary management via Telegram Admin Control Center.
-- Safe to run multiple times in the Supabase SQL Editor.
-- ============================================================================

CREATE TABLE IF NOT EXISTS glossary_terms (
    term_key TEXT PRIMARY KEY,
    source_term TEXT NOT NULL,
    target_sorani TEXT NOT NULL,
    updated_by TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_glossary_terms_updated_at
    ON glossary_terms (updated_at DESC);

ALTER TABLE glossary_terms ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public'
          AND tablename = 'glossary_terms'
          AND policyname = 'service_role_all_glossary_terms'
    ) THEN
        CREATE POLICY service_role_all_glossary_terms
            ON glossary_terms
            FOR ALL
            TO service_role
            USING (TRUE)
            WITH CHECK (TRUE);
    END IF;
END $$;
