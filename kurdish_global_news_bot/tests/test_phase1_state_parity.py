"""
Phase 1 Tests — Supabase & GitHub Actions State Parity + Source Cleanup

Verifies:
- SQLite & Supabase `published_events` parity (upsert, get, update, recent, prune)
- SQLite & Supabase `bot_state` KV parity with type preservation
- Pipeline + LivePostUpdater execution on SupabaseDatabase (no SQLite-only guard)
- XVideoSource persistent cursor rotation across all 16 accounts across restarts
- XVideoSource persistent HTTP 429 cooldown across restarts & expiry resume
- Kurdistan24 Sorani RSS feed deduplication across active sources
- Backward-compatible `sources.official_source` alias
- Idempotent SQL migration & GitHub Actions workflow wiring
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio

import config
from core.pipeline import ArticlePipeline
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from sources.kurdistan_source import KURDISTAN_FEEDS
from sources.x_video_source import (
    X_ROTATION_CURSOR_STATE_KEY,
    X_SYNDICATION_COOLDOWN_STATE_KEY,
    XVideoSource,
)
from storage.database import Database
from storage.migrations import get_db_version, run_migrations
from storage.models import Article, PublishedEvent
from storage.supabase_db import SupabaseDatabase


# ─────────────────────────────────────────────────────────────
# In-memory Mock PostgREST transport for deterministic Supabase parity tests
# ─────────────────────────────────────────────────────────────


class MockSupabaseStore:
    """Simulates Supabase PostgREST endpoints for `published_events` and `bot_state`."""

    def __init__(self) -> None:
        self.published_events: dict[str, dict[str, Any]] = {}
        self.bot_state: dict[str, dict[str, Any]] = {}
        self.articles: dict[int, dict[str, Any]] = {}
        self.events: dict[str, dict[str, Any]] = {}
        self.requests: list[tuple[str, str]] = []

    def build_client(self) -> httpx.AsyncClient:
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path.rsplit("/rest/v1/", 1)[-1]
            qs = parse_qs(request.url.query.decode("utf-8"))
            self.requests.append((request.method, path))
            body = json.loads(request.content.decode("utf-8")) if request.content else None

            if path == "published_events":
                return self._handle_published_events(request.method, qs, body)
            if path == "bot_state":
                return self._handle_bot_state(request.method, qs, body)
            if path == "articles":
                return httpx.Response(200, json=[])
            if path == "events":
                return httpx.Response(200, json=[{"id": 1}])
            return httpx.Response(200, json=[])

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    def _handle_published_events(
        self, method: str, qs: dict[str, list[str]], body: Any
    ) -> httpx.Response:
        if method == "POST":
            fp = body["event_fingerprint"]
            self.published_events[fp] = dict(body)
            return httpx.Response(201, json=[self.published_events[fp]])

        if method == "GET":
            rows = list(self.published_events.values())
            if "event_fingerprint" in qs:
                target = qs["event_fingerprint"][0].removeprefix("eq.")
                rows = [r for r in rows if r["event_fingerprint"] == target]
            if "published_at" in qs:
                cond = qs["published_at"][0]
                if cond.startswith("gte."):
                    cutoff = cond.removeprefix("gte.")
                    rows = [r for r in rows if r["published_at"] >= cutoff]
            rows.sort(key=lambda r: r.get("published_at", ""), reverse=True)
            if "limit" in qs:
                rows = rows[: int(qs["limit"][0])]
            return httpx.Response(200, json=rows)

        if method == "PATCH":
            target = qs["event_fingerprint"][0].removeprefix("eq.")
            if target not in self.published_events:
                return httpx.Response(200, json=[])
            self.published_events[target].update(body)
            return httpx.Response(200, json=[self.published_events[target]])

        if method == "DELETE":
            cond = qs.get("published_at", [""])[0]
            removed = []
            if cond.startswith("lt."):
                cutoff = cond.removeprefix("lt.")
                for fp in list(self.published_events.keys()):
                    if self.published_events[fp]["published_at"] < cutoff:
                        removed.append(self.published_events.pop(fp))
            return httpx.Response(200, json=removed)

        return httpx.Response(405, json={"message": "Method not allowed"})

    def _handle_bot_state(
        self, method: str, qs: dict[str, list[str]], body: Any
    ) -> httpx.Response:
        if method == "POST":
            key = body["key"]
            self.bot_state[key] = dict(body)
            return httpx.Response(201, json=[self.bot_state[key]])

        if method == "GET":
            rows = list(self.bot_state.values())
            if "key" in qs:
                cond = qs["key"][0]
                if cond.startswith("eq."):
                    target = cond.removeprefix("eq.")
                    rows = [r for r in rows if r["key"] == target]
                elif cond.startswith("in.(") and cond.endswith(")"):
                    inner = cond[4:-1]
                    wanted = {item.strip().strip('"') for item in inner.split(",") if item.strip()}
                    rows = [r for r in rows if r["key"] in wanted]
            if "limit" in qs:
                rows = rows[: int(qs["limit"][0])]
            return httpx.Response(200, json=rows)

        if method == "DELETE":
            target = qs["key"][0].removeprefix("eq.")
            removed = [self.bot_state.pop(target)] if target in self.bot_state else []
            return httpx.Response(200, json=removed)

        return httpx.Response(405, json={"message": "Method not allowed"})


@pytest_asyncio.fixture
async def sqlite_db(tmp_path: Path):
    db = Database(db_path=tmp_path / "phase1.db")
    await db.connect()
    await run_migrations(db.conn)
    yield db
    await db.close()


@pytest_asyncio.fixture
async def supabase_pair():
    store = MockSupabaseStore()
    client = store.build_client()
    db = SupabaseDatabase(
        url="https://example.supabase.co",
        key="service-role-test-key",
        client=client,
        max_retries=1,
        base_backoff=0.0,
    )
    yield db, store
    await client.aclose()


# ─────────────────────────────────────────────────────────────
# A & B. Published Events Parity (SQLite & Supabase)
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_published_events_crud_and_prune_sqlite(sqlite_db: Database):
    now = datetime.now(timezone.utc)
    old = now - timedelta(hours=200)

    ev_fresh = PublishedEvent(
        event_fingerprint="fp_fresh_1",
        telegram_chat_id="@KurdishGlobalNews",
        telegram_message_id=1001,
        has_media=True,
        is_breaking=False,
        source_domains=["reuters.com", "REUTERS.COM"],
        update_count=0,
        rendered_text="<b>سەردێڕی هەواڵ</b>",
        published_at=now.isoformat(),
        last_updated_at=now.isoformat(),
    )
    ev_old = PublishedEvent(
        event_fingerprint="fp_old_1",
        telegram_chat_id="@KurdishGlobalNews",
        telegram_message_id=1002,
        has_media=False,
        is_breaking=False,
        source_domains=["bbc.com"],
        update_count=0,
        rendered_text="old post",
        published_at=old.isoformat(),
        last_updated_at=old.isoformat(),
    )
    await sqlite_db.upsert_published_event(ev_fresh)
    await sqlite_db.upsert_published_event(ev_old)

    loaded = await sqlite_db.get_published_event("fp_fresh_1")
    assert loaded is not None
    assert loaded.telegram_message_id == 1001
    assert loaded.source_domains == ["reuters.com"]
    assert loaded.is_breaking is False

    updated = await sqlite_db.update_published_event(
        "fp_fresh_1",
        is_breaking=True,
        source_domains=["reuters.com", "aljazeera.net"],
        update_count=1,
        rendered_text="<b>🔴 بەپەلە | سەردێڕی هەواڵ</b>",
    )
    assert updated is not None
    assert updated.is_breaking is True
    assert updated.update_count == 1
    assert updated.source_domains == ["reuters.com", "aljazeera.net"]

    missing = await sqlite_db.update_published_event("does_not_exist", is_breaking=True)
    assert missing is None

    recent = await sqlite_db.get_recent_published_events(hours=24)
    assert [e.event_fingerprint for e in recent] == ["fp_fresh_1"]

    pruned = await sqlite_db.prune_published_events(older_than_hours=48)
    assert pruned == 1
    assert await sqlite_db.get_published_event("fp_old_1") is None
    assert await sqlite_db.get_published_event("fp_fresh_1") is not None


@pytest.mark.asyncio
async def test_published_events_crud_and_prune_supabase(supabase_pair):
    sb, _ = supabase_pair
    now = datetime.now(timezone.utc)
    old = now - timedelta(hours=200)

    ev_fresh = PublishedEvent(
        event_fingerprint="fp_sb_1",
        telegram_chat_id="@KurdishGlobalNews",
        telegram_message_id=2001,
        has_media=True,
        is_breaking=False,
        source_domains=["apnews.com", "APNEWS.COM"],
        update_count=0,
        rendered_text="<b>هەواڵی نوێ</b>",
        published_at=now.isoformat(),
        last_updated_at=now.isoformat(),
    )
    ev_old = PublishedEvent(
        event_fingerprint="fp_sb_old",
        telegram_chat_id="@KurdishGlobalNews",
        telegram_message_id=2002,
        has_media=False,
        is_breaking=False,
        source_domains=["bbc.com"],
        update_count=0,
        rendered_text="old sb",
        published_at=old.isoformat(),
        last_updated_at=old.isoformat(),
    )
    await sb.upsert_published_event(ev_fresh)
    await sb.upsert_published_event(ev_old)

    loaded = await sb.get_published_event("fp_sb_1")
    assert isinstance(loaded, PublishedEvent)
    assert loaded.telegram_message_id == 2001
    assert loaded.source_domains == ["apnews.com"]

    updated = await sb.update_published_event(
        "fp_sb_1",
        is_breaking=True,
        source_domains=["apnews.com", "reuters.com"],
        update_count=2,
    )
    assert isinstance(updated, PublishedEvent)
    assert updated.is_breaking is True
    assert updated.update_count == 2
    assert updated.source_domains == ["apnews.com", "reuters.com"]

    recent = await sb.get_recent_published_events(hours=24)
    assert [e.event_fingerprint for e in recent] == ["fp_sb_1"]

    pruned = await sb.prune_published_events(older_than_hours=48)
    assert pruned == 1
    assert await sb.get_published_event("fp_sb_old") is None


# ─────────────────────────────────────────────────────────────
# C. Persistent Bot State KV Parity & Type Restoration
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_bot_state_parity_sqlite_and_supabase(sqlite_db: Database, supabase_pair):
    sb, _ = supabase_pair
    ts = datetime(2026, 6, 1, 12, 30, 0, tzinfo=timezone.utc)

    for backend in (sqlite_db, sb):
        assert await backend.get_bot_state("missing_key", default="fallback") == "fallback"

        await backend.set_bot_state("bot_paused", True)
        await backend.set_bot_state("x_rotation_cursor", 7)
        await backend.set_bot_state("ratio_float", 0.75)
        await backend.set_bot_state("cooldown_ts", ts)
        await backend.set_bot_state("meta_dict", {"a": 1, "flags": [True, False]})

        paused = await backend.get_bot_state("bot_paused")
        cursor = await backend.get_bot_state("x_rotation_cursor")
        ratio = await backend.get_bot_state("ratio_float")
        cd_ts = await backend.get_bot_state("cooldown_ts")
        meta = await backend.get_bot_state("meta_dict")

        assert paused is True and isinstance(paused, bool)
        assert cursor == 7 and type(cursor) is int
        assert ratio == 0.75 and isinstance(ratio, float)
        assert cd_ts == ts.isoformat()
        assert meta == {"a": 1, "flags": [True, False]}

        # Atomic overwrite
        await backend.set_bot_state("bot_paused", False)
        assert await backend.get_bot_state("bot_paused") is False

        batch = await backend.get_bot_states(["bot_paused", "x_rotation_cursor"])
        assert batch == {"bot_paused": False, "x_rotation_cursor": 7}

        deleted = await backend.delete_bot_state("ratio_float")
        assert deleted is True
        assert await backend.delete_bot_state("ratio_float") is False
        assert await backend.get_bot_state("ratio_float", default=-1) == -1


# ─────────────────────────────────────────────────────────────
# D. Pipeline LivePostUpdater Integration with SupabaseDatabase
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_pipeline_live_update_runs_on_supabase_database(supabase_pair):
    sb, store = supabase_pair
    now = datetime.now(timezone.utc)

    existing_fp = "ev_sb_live_123"
    await sb.upsert_published_event(
        PublishedEvent(
            event_fingerprint=existing_fp,
            telegram_chat_id="@KurdishGlobalNews",
            telegram_message_id=777,
            has_media=True,
            is_breaking=False,
            source_domains=["reuters.com"],
            update_count=0,
            rendered_text="<b>هەواڵی سەرەتایی لە هەولێر</b>\n\nوردەکاری سەرەتایی بڵاوکرایەوە.",
            published_at=now.isoformat(),
            last_updated_at=now.isoformat(),
        )
    )

    publisher = MagicMock()
    publisher._channel_id = "@KurdishGlobalNews"
    publisher.edit_live_post = AsyncMock(return_value=(True, "ok"))
    publisher.publish_article = AsyncMock(return_value=999)

    # Stub article status update so Supabase mock doesn't need full articles table
    sb.update_article_status = AsyncMock()  # type: ignore[method-assign]

    pipeline = ArticlePipeline(
        db=sb,
        publisher=publisher,
        health=HealthMonitor(),
        metrics=Metrics(),
    )

    incoming = Article(
        id=42,
        canonical_url="https://www.aljazeera.net/news/2026/erbil-update",
        original_url="https://www.aljazeera.net/news/2026/erbil-update",
        original_title="Erbil official confirms 12 injured in incident",
        translated_title="بەرپرسێکی هەولێر پشتڕاستی کردەوە ١٢ کەس بریندار بوون",
        translated_summary="وەزارەتی تەندروستی هەرێمی کوردستان ڕایگەیاند ١٢ کەس لە ڕووداوەکەی هەولێر بریندار بوون.",
        source_name="Al Jazeera",
        category="kurdistan",
        region="kurdistan_bashur",
        event_fingerprint=existing_fp,
        importance_score=8.5,
    )

    ok = await pipeline._publish_immediately(incoming)
    assert ok is True
    # Edited in place instead of posting a duplicate
    publisher.edit_live_post.assert_awaited_once()
    publisher.publish_article.assert_not_awaited()

    updated = await sb.get_published_event(existing_fp)
    assert updated is not None
    assert updated.update_count == 1
    assert updated.is_breaking is True
    assert "aljazeera.net" in updated.source_domains


# ─────────────────────────────────────────────────────────────
# E & F. XVideoSource Persistent Rotation & 429 Cooldown Across Restarts
# ─────────────────────────────────────────────────────────────


def _make_16_accounts() -> list[dict[str, Any]]:
    return [
        {
            "handle": f"acct_{i:02d}",
            "display_name": f"Account {i:02d}",
            "region": "middle_east" if i < 6 else "global",
            "credibility_tier": 2,
            "is_official_media": True,
        }
        for i in range(16)
    ]


@pytest.mark.asyncio
async def test_x_video_rotation_persists_across_restarts_covering_all_16_accounts(
    sqlite_db: Database,
):
    accounts = _make_16_accounts()
    seen_handles: set[str] = set()
    batches: list[list[str]] = []

    async def noop_sleep(_: float) -> None:
        return None

    for _cycle in range(4):
        # Brand new instance simulates a fresh `--once` GitHub Actions restart
        src = XVideoSource(
            accounts=accounts,
            mirrors=[],
            batch_size=5,
            sleep_fn=noop_sleep,
            rand_uniform_fn=lambda a, b: 0.0,
            state_store=sqlite_db,
        )
        batch_handles: list[str] = []

        async def fake_syndication(acc):
            batch_handles.append(acc["handle"])
            return [], False

        src.fetch_channel_syndication = fake_syndication  # type: ignore[method-assign]
        src.fetch_google_news_rss_fallback = AsyncMock(return_value=[])  # type: ignore[method-assign]
        src._ddg_fallback_discover = AsyncMock(return_value=[])  # type: ignore[method-assign]

        await src.fetch_articles()
        batches.append(batch_handles)
        seen_handles.update(batch_handles)

    # All 16 accounts must be visited fairly across 4 cycles (5+5+5+5 = 20 slots)
    assert len(seen_handles) == 16
    assert batches[0] != batches[1] != batches[2]
    assert await sqlite_db.get_bot_state(X_ROTATION_CURSOR_STATE_KEY) == (20 % 16)


@pytest.mark.asyncio
async def test_x_video_corrupted_cursor_falls_back_cleanly(sqlite_db: Database):
    await sqlite_db.set_bot_state(X_ROTATION_CURSOR_STATE_KEY, "not-an-integer")
    src = XVideoSource(accounts=_make_16_accounts(), batch_size=5, state_store=sqlite_db)
    await src.load_persisted_state()
    assert src._rotation_cursor == 0


@pytest.mark.asyncio
async def test_x_video_429_cooldown_persists_across_restart_and_resumes_after_expiry(
    sqlite_db: Database,
):
    accounts = _make_16_accounts()[:5]
    clock = {"epoch": 1_700_000_000.0, "mono": 100.0}

    # Process 1: hits HTTP 429 on syndication
    src1 = XVideoSource(
        accounts=accounts,
        mirrors=[],
        batch_size=5,
        cooldown_seconds=300.0,
        monotonic_fn=lambda: clock["mono"],
        wall_clock_fn=lambda: clock["epoch"],
        state_store=sqlite_db,
    )
    src1._http_get_with_status = AsyncMock(return_value=(429, None, {"Retry-After": "120"}))  # type: ignore[method-assign]

    items, ok = await src1.fetch_channel_syndication(accounts[0])
    assert items == [] and ok is False
    assert src1.is_syndication_cooldown_active() is True
    persisted_cd = await sqlite_db.get_bot_state(X_SYNDICATION_COOLDOWN_STATE_KEY)
    assert isinstance(persisted_cd, str) and persisted_cd

    # Process 2 (100 seconds later, fresh instance): cooldown MUST still be active
    clock["epoch"] += 100.0
    clock["mono"] = 5.0  # fresh process monotonic clock!
    src2 = XVideoSource(
        accounts=accounts,
        mirrors=[],
        batch_size=5,
        cooldown_seconds=300.0,
        monotonic_fn=lambda: clock["mono"],
        wall_clock_fn=lambda: clock["epoch"],
        state_store=sqlite_db,
    )
    await src2.load_persisted_state()
    assert src2.is_syndication_cooldown_active() is True

    # Process 3 (after 305s total): cooldown expired -> resumes syndication cleanly
    clock["epoch"] += 210.0
    clock["mono"] = 10.0
    src3 = XVideoSource(
        accounts=accounts,
        mirrors=[],
        batch_size=5,
        cooldown_seconds=300.0,
        monotonic_fn=lambda: clock["mono"],
        wall_clock_fn=lambda: clock["epoch"],
        state_store=sqlite_db,
    )
    await src3.load_persisted_state()
    assert src3.is_syndication_cooldown_active() is False


# ─────────────────────────────────────────────────────────────
# G & H. Source Cleanup & Backward Compatibility
# ─────────────────────────────────────────────────────────────


def test_kurdistan24_sorani_rss_registered_only_once():
    target_url = "https://www.kurdistan24.net/ckb/rss.xml"
    enabled_rss_matches = [
        f for f in config.RSS_FEEDS if f.get("enabled") and f.get("url") == target_url
    ]
    kurdistan_feed_matches = [f for f in KURDISTAN_FEEDS if f.get("url") == target_url]

    assert len(enabled_rss_matches) == 1
    assert len(kurdistan_feed_matches) == 0


def test_official_source_backward_compatible_import():
    from sources import official_source, official_sources

    assert official_source.OfficialSourcesAdapter is official_sources.OfficialSourcesAdapter
    assert official_source.OFFICIAL_FEEDS is official_sources.OFFICIAL_FEEDS


# ─────────────────────────────────────────────────────────────
# I & J. SQLite Migration 12, Supabase SQL Migration, GitHub Actions Workflow
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_sqlite_migration_12_and_sql_migration_file(tmp_path: Path):
    db = Database(db_path=tmp_path / "mig12.db")
    await db.connect()
    await run_migrations(db.conn)
    assert await get_db_version(db.conn) >= 12
    await db.close()

    sql_path = Path(__file__).resolve().parent.parent / "storage" / "sql" / "001_phase1_published_events_and_bot_state.sql"
    assert sql_path.is_file()
    sql_text = sql_path.read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS published_events" in sql_text
    assert "CREATE TABLE IF NOT EXISTS bot_state" in sql_text
    assert "CREATE INDEX IF NOT EXISTS" in sql_text


def test_github_actions_workflow_wires_llm_and_x_secrets_safely():
    wf_path = Path(__file__).resolve().parent.parent.parent / ".github" / "workflows" / "news_bot.yml"
    assert wf_path.is_file()
    wf = wf_path.read_text(encoding="utf-8")

    assert "LLM_TRANSLATOR_ENABLED" in wf
    assert "LLM_API_KEY: ${{ secrets.LLM_API_KEY }}" in wf
    assert "LLM_MODEL" in wf
    assert "X_PROXY_URL: ${{ secrets.X_PROXY_URL }}" in wf
    assert "X_COOKIES_PATH" in wf
    assert "chmod 600" in wf
    assert "python main.py --once" in wf
    assert "workflow_dispatch" in wf
    assert "Cleanup Temporary X Cookies File" in wf
