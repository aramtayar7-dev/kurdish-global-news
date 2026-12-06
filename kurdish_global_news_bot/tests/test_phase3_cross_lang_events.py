"""
Phase 3 Tests — Cross-Language Event Intelligence & Reader Trust Badge

Verifies:
- Deterministic canonical event key alignment across Arabic, English, and Central Kurdish (Sorani)
- Anti-collision guard rejecting generic-only terms (Iraq, Iran, Military, Government, Attack, President)
- Persistent cross-language lookup in SQLite (Migration 13) and Supabase
- LivePostUpdater cross-language matching, independent source counting, and persistent
  multi-source Breaking News promotion across process restarts without duplicate posts
- RTL-safe Sorani corroboration trust badge (`✅ پشتڕاستکراوە (٢ سەرچاوە)`)
  rendered only for >= 2 DB-backed independent sources and updated without duplication
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio

from processing.content_formatter import (
    ContentFormatter,
    format_corroboration_badge,
    to_kurdish_numerals,
    upsert_corroboration_badge,
)
from processing.deduplicator import (
    compute_canonical_event_key,
    resolve_article_canonical_event_key,
)
from processing.live_event_updater import LivePostUpdater, extract_source_domain
from storage.database import Database
from storage.migrations import get_db_version, run_migrations
from storage.models import Article, PublishedEvent
from storage.supabase_db import SupabaseDatabase


# ─────────────────────────────────────────────────────────────
# A–D. Cross-Language Canonical Event Identity & Anti-Collision Guards
# ─────────────────────────────────────────────────────────────


def test_canonical_event_key_aligns_arabic_english_and_sorani_same_event():
    k_ar = compute_canonical_event_key(
        title="هجوم بطائرة مسيرة يستهدف مطار أربيل الدولي",
    )
    k_en = compute_canonical_event_key(
        title="Drone hits Erbil international airport",
    )
    k_ckb = compute_canonical_event_key(
        title="بە درۆن هێرش کرایە سەر فڕۆکەخانەی نێودەوڵەتیی هەولێر",
    )

    assert k_ar.startswith("xev:")
    assert k_ar == k_en == k_ckb


def test_canonical_event_key_rejects_generic_only_terms_no_false_merges():
    generic_headlines = [
        "Iraq military issues statement on border security",
        "Iran president discusses regional security with officials",
        "Government forces respond to attack in Iraq",
        "Iran military conducts exercises",
        "President meets foreign minister for talks in Washington",
    ]
    for h in generic_headlines:
        assert compute_canonical_event_key(title=h) == "", f"Unexpected canonical key for generic headline: {h}"

    # Generic-only Gemini event_key must also be rejected
    assert compute_canonical_event_key(event_key="iraq_attack") == ""
    assert compute_canonical_event_key(event_key="iran_military") == ""
    assert compute_canonical_event_key(event_key="president_talks") == ""

    # Specific Gemini event_key IS accepted
    assert compute_canonical_event_key(event_key="erbil_airport_drone_strike") == "ek:erbil_airport_drone_strike"


def test_canonical_event_key_separates_distinct_events_in_same_region():
    k_erbil_drone = compute_canonical_event_key(title="Drone hits Erbil airport")
    k_kirkuk_quake = compute_canonical_event_key(title="Earthquake hits Kirkuk in Iraq")
    k_baghdad_salary = compute_canonical_event_key(title="Baghdad and Kurdistan agree on civil servant salaries budget")
    k_gaza_ceasefire = compute_canonical_event_key(title="Gaza ceasefire truce agreement announced")

    keys = [k_erbil_drone, k_kirkuk_quake, k_baghdad_salary, k_gaza_ceasefire]
    assert all(k.startswith("xev:") for k in keys)
    assert len(set(keys)) == len(keys)


# ─────────────────────────────────────────────────────────────
# E–H. Cross-Language LivePostUpdater & Persistent Multi-Source Breaking
# ─────────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def sqlite_db(tmp_path: Path):
    db = Database(db_path=tmp_path / "phase3.db")
    await db.connect()
    await run_migrations(db.conn)
    yield db
    await db.close()


@pytest.mark.asyncio
async def test_cross_language_live_update_and_breaking_promotion_across_restarts_sqlite(
    sqlite_db: Database,
):
    assert await get_db_version(sqlite_db.conn) >= 13

    now = datetime.now(timezone.utc)
    formatter = ContentFormatter()

    # Step 1: Initial Arabic story published (single source -> NOT breaking, NO trust badge)
    art_ar = Article(
        original_url="https://www.aljazeera.net/news/2026/erbil-airport-drone",
        original_title="هجوم بطائرة مسيرة يستهدف مطار أربيل الدولي",
        translated_title="بە درۆن هێرش کرایە سەر فڕۆکەخانەی هەولێر",
        translated_summary="سەرچاوە ئەمنییەکان ڕایانگەیاند درۆنێک ئاراستەی فڕۆکەخانەی هەولێر کراوە.",
        source_name="Al Jazeera",
        category="kurdistan",
        is_breaking=False,
    )
    art_ar.compute_event_fingerprint()
    canon_ar = resolve_article_canonical_event_key(art_ar)
    assert canon_ar.startswith("xev:")

    initial_caption = formatter.format_caption(art_ar)
    assert "پشتڕاستکراوە" not in initial_caption
    assert "🔴 بەپەلە" not in initial_caption

    await sqlite_db.upsert_published_event(
        PublishedEvent(
            event_fingerprint=art_ar.event_fingerprint,
            telegram_chat_id="@KurdishGlobalNews",
            telegram_message_id=4001,
            has_media=True,
            is_breaking=False,
            source_domains=[extract_source_domain(art_ar.original_url, art_ar.source_name)],
            update_count=0,
            rendered_text=initial_caption,
            published_at=now.isoformat(),
            last_updated_at=now.isoformat(),
            canonical_event_key=canon_ar,
        )
    )

    # Verify same-domain second URL does NOT inflate source count
    assert extract_source_domain("https://www.aljazeera.net/news/2026/second-link", "Al Jazeera") == "aljazeera.net"

    # Step 2 (Simulated Restart — brand new LivePostUpdater instance!):
    # English Reuters story arrives with a DIFFERENT event_fingerprint but SAME canonical_event_key
    art_en = Article(
        original_url="https://www.reuters.com/world/middle-east/erbil-airport-drone-2026",
        original_title="Drone hits Erbil international airport, air defenses respond",
        translated_title="درۆنێک فڕۆکەخانەی هەولێری کردە ئامانج و بەرگریی ئاسمانی وەڵامی دایەوە",
        translated_summary="بەرپرسان پشتڕاستیان کردەوە بەرگریی ئاسمانی ٢ درۆنی لە نزیک فڕۆکەخانەی هەولێر خستووەتە خوارەوە.",
        source_name="Reuters",
        category="kurdistan",
        is_breaking=False,
    )
    art_en.compute_event_fingerprint()
    assert art_en.event_fingerprint != art_ar.event_fingerprint

    publisher = MagicMock()
    publisher._channel_id = "@KurdishGlobalNews"
    publisher.edit_live_post = AsyncMock(return_value=(True, "ok"))

    updater_run2 = LivePostUpdater()
    res2 = await updater_run2.try_apply_live_update(art_en, sqlite_db, publisher, now=now)
    assert res2.handled is True
    assert res2.action == "edited_in_place"
    assert res2.message_id == 4001
    assert res2.promoted_to_breaking is True

    edited_text_2 = publisher.edit_live_post.call_args.kwargs["new_text"]
    assert "🔴 بەپەلە" in edited_text_2
    assert "✅ پشتڕاستکراوە (٢ سەرچاوە)" in edited_text_2
    assert edited_text_2.count("پشتڕاستکراوە") == 1
    assert len(edited_text_2) <= 1024

    # Step 3 (Another Restart — 3rd independent Sorani source corroborates):
    art_ckb = Article(
        original_url="https://www.rudaw.net/sorani/kurdistan/erbil-drone-2026",
        original_title="بە درۆن هێرش کرایە سەر فڕۆکەخانەی هەولێر و زیانەکان ڕاگەیەندران",
        translated_title="بە درۆن هێرش کرایە سەر فڕۆکەخانەی هەولێر و زیانەکان ڕاگەیەندران",
        translated_summary="دژەتیرۆری کوردستان بەیاننامەی فەرمی بڵاوکردەوە و ڕایگەیاند هیچ زیانێکی گیانی نەبووە.",
        source_name="Rudaw",
        category="kurdistan",
        is_breaking=False,
    )
    art_ckb.compute_event_fingerprint()

    publisher.edit_live_post.reset_mock()
    updater_run3 = LivePostUpdater()
    res3 = await updater_run3.try_apply_live_update(art_ckb, sqlite_db, publisher, now=now)
    assert res3.handled is True
    assert res3.action == "edited_in_place"

    edited_text_3 = publisher.edit_live_post.call_args.kwargs["new_text"]
    assert "✅ پشتڕاستکراوە (٣ سەرچاوە)" in edited_text_3
    assert "✅ پشتڕاستکراوە (٢ سەرچاوە)" not in edited_text_3
    assert edited_text_3.count("پشتڕاستکراوە") == 1

    stored = await sqlite_db.get_published_event(art_ar.event_fingerprint)
    assert stored is not None
    assert stored.is_breaking is True
    assert stored.update_count == 2
    assert set(stored.source_domains) == {"aljazeera.net", "reuters.com", "rudaw.net"}


@pytest.mark.asyncio
async def test_supabase_get_published_event_by_canonical_key():
    now = datetime.now(timezone.utc)
    rows_store: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.rsplit("/rest/v1/", 1)[-1]
        qs = parse_qs(request.url.query.decode("utf-8"))
        if path != "published_events":
            return httpx.Response(200, json=[])
        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            rows_store[:] = [r for r in rows_store if r["event_fingerprint"] != body["event_fingerprint"]]
            rows_store.append(body)
            return httpx.Response(201, json=[body])
        if request.method == "GET":
            res = list(rows_store)
            if "canonical_event_key" in qs:
                ck = qs["canonical_event_key"][0].removeprefix("eq.")
                res = [r for r in res if r.get("canonical_event_key") == ck]
            if "event_fingerprint" in qs:
                fp = qs["event_fingerprint"][0].removeprefix("eq.")
                res = [r for r in res if r.get("event_fingerprint") == fp]
            return httpx.Response(200, json=res[:1])
        return httpx.Response(200, json=[])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sb = SupabaseDatabase(
        url="https://example.supabase.co",
        key="test-key",
        client=client,
        max_retries=1,
        base_backoff=0.0,
    )
    await sb.upsert_published_event(
        PublishedEvent(
            event_fingerprint="fp_sb_ar",
            telegram_chat_id="@KurdishGlobalNews",
            telegram_message_id=5555,
            has_media=True,
            is_breaking=False,
            source_domains=["aljazeera.net"],
            update_count=0,
            rendered_text="<b>هەواڵ</b>",
            published_at=now.isoformat(),
            last_updated_at=now.isoformat(),
            canonical_event_key="xev:abc123",
        )
    )
    found = await sb.get_published_event_by_canonical_key("xev:abc123", hours=2.0)
    assert found is not None
    assert found.telegram_message_id == 5555
    assert found.canonical_event_key == "xev:abc123"
    await client.aclose()


# ─────────────────────────────────────────────────────────────
# I–L. Reader Corroboration Trust Badge & Migration SQL File
# ─────────────────────────────────────────────────────────────


def test_corroboration_badge_formatting_and_idempotency():
    assert to_kurdish_numerals(2) == "٢"
    assert to_kurdish_numerals(12) == "١٢"
    assert format_corroboration_badge(0) == ""
    assert format_corroboration_badge(1) == ""
    assert format_corroboration_badge(2) == "✅ پشتڕاستکراوە (٢ سەرچاوە)"
    assert format_corroboration_badge(4) == "✅ پشتڕاستکراوە (٤ سەرچاوە)"

    fmt = ContentFormatter()
    single = Article(
        translated_title="سەردێڕی تاقیکاری لە هەولێر",
        translated_summary="ئەمە هەواڵێکی تاقیکارییە لە سەرچاوەیەکەوە.",
        source_name="Reuters",
        category="kurdistan",
        corroborated_source_count=1,
    )
    cap_single = fmt.format_caption(single)
    msg_single = fmt.format_telegram_message(single)
    assert "پشتڕاستکراوە" not in cap_single
    assert "پشتڕاستکراوە" not in msg_single

    multi = Article(
        translated_title="سەردێڕی تاقیکاری لە هەولێر",
        translated_summary="ئەمە هەواڵێکی پشتڕاستکراوە لە چەند سەرچاوەیەکەوە.",
        source_name="Reuters",
        category="kurdistan",
        corroborated_source_count=2,
    )
    cap_multi = fmt.format_caption(multi)
    msg_multi = fmt.format_telegram_message(multi)
    assert "✅ پشتڕاستکراوە (٢ سەرچاوە)" in cap_multi
    assert "✅ پشتڕاستکراوە (٢ سەرچاوە)" in msg_multi
    assert len(cap_multi) <= 1024

    # Idempotent upgrade 2 -> 3 -> 3 never duplicates badge
    upgraded = upsert_corroboration_badge(cap_multi, 3)
    upgraded_twice = upsert_corroboration_badge(upgraded, 3)
    assert upgraded == upgraded_twice
    assert "✅ پشتڕاستکراوە (٣ سەرچاوە)" in upgraded
    assert upgraded.count("✅ پشتڕاستکراوە") == 1


def test_phase3_sql_migration_file_exists_and_is_idempotent():
    sql_path = Path(__file__).resolve().parent.parent / "storage" / "sql" / "002_phase3_canonical_event_key.sql"
    assert sql_path.is_file()
    sql = sql_path.read_text(encoding="utf-8")
    assert "ADD COLUMN IF NOT EXISTS canonical_event_key" in sql
    assert "CREATE INDEX IF NOT EXISTS idx_published_events_canonical_key" in sql
