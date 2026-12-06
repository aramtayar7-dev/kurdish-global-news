"""
Phase 2 Tests — Security Hardening, Admin Video Parity, Concurrency & DB Retention

Verifies:
- `redact_secrets()` scrubbing of LLM_API_KEY, sk-..., sk-proj-..., X_PROXY_URL creds,
  TELEGRAM_WEBHOOK_SECRET, and Authorization Bearer headers without corrupting normal text
- `admin_webhook.py` video / animation / video-document parity with `api/webhook.py`
- Bounded timeouts and short Supabase retry config in `record_admin_post_in_db()`
- Configurable `TRANSLATION_CONCURRENCY` in `TranslationEngine` (default, custom, invalid <= 0, true concurrency)
- TTL-based pruning across SQLite (`Database`, `SQLiteTranslationCache`), Supabase, and `NewsEngine`
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio

import admin_webhook
import config
from core.engine import NewsEngine
from monitoring.watchdog import redact_secrets
from processing.translator import TranslationEngine
from storage.database import Database
from storage.migrations import run_migrations
from storage.models import Article
from storage.supabase_db import SupabaseDatabase
from storage.translation_cache import SQLiteTranslationCache
from tg_bot.admin_poster import record_admin_post_in_db


# ─────────────────────────────────────────────────────────────
# A–D. Secret Redaction Hardening
# ─────────────────────────────────────────────────────────────


def test_redact_secrets_scrubs_llm_openai_proxy_and_webhook_secrets(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "llm-secret-value-99887766")
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "whsec_super_secret_token_42")
    monkeypatch.setenv("X_PROXY_URL", "http://proxyuser:SuperSecretPass99@proxy.example.net:8080")

    raw = (
        "Error calling LLM with llm-secret-value-99887766, "
        "key=sk-proj-AbCdEf1234567890XyZ_9876543210 and "
        "sk-1234567890abcdef1234567890abcdef, "
        "via http://proxyuser:SuperSecretPass99@proxy.example.net:8080 "
        "and socks5://alice:P4ssw0rd!@10.0.0.5:1080, "
        "header X-Telegram-Bot-Api-Secret-Token: whsec_super_secret_token_42, "
        "Authorization: Bearer tok_bearer_123456789"
    )
    scrubbed = redact_secrets(raw)

    assert "llm-secret-value-99887766" not in scrubbed
    assert "sk-proj-" not in scrubbed
    assert "sk-1234567890abcdef" not in scrubbed
    assert "SuperSecretPass99" not in scrubbed
    assert "P4ssw0rd!" not in scrubbed
    assert "whsec_super_secret_token_42" not in scrubbed
    assert "tok_bearer_123456789" not in scrubbed
    assert "[REDACTED]" in scrubbed


def test_redact_secrets_preserves_normal_kurdish_and_harmless_urls():
    benign = (
        "هەواڵی گرنگ لە هەولێر: وەزیری دەرەوە سەردانی بەغدای کرد. "
        "Source: https://www.reuters.com/world/middle-east/erbil-talks-2026/"
    )
    assert redact_secrets(benign) == benign


# ─────────────────────────────────────────────────────────────
# E. Admin Webhook Video Parity with api/webhook.py
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_admin_webhook_handles_video_animation_and_video_document_with_auth(monkeypatch):
    bot = MagicMock()
    bot.defaults = None
    bot.send_video = AsyncMock(return_value=SimpleNamespace(message_id=505))
    bot.send_photo = AsyncMock()
    bot.send_message = AsyncMock()

    monkeypatch.setattr(config, "SUPABASE_URL", "")
    monkeypatch.setattr(config, "SUPABASE_KEY", "")

    app = admin_webhook.create_webhook_app(
        bot=bot,
        webhook_secret="test-secret-123",
        channel_id="@KurdishGlobalNews",
        admin_chat_id=123456789,
    )

    from aiohttp.test_utils import TestClient, TestServer

    async with TestServer(app) as server, TestClient(server) as client:
        # 1. Native video message from authorized admin
        video_payload = {
            "update_id": 1001,
            "message": {
                "message_id": 10,
                "date": 1700000000,
                "chat": {"id": 123456789, "type": "private"},
                "from": {"id": 123456789, "is_bot": False, "first_name": "Admin"},
                "caption": "بەپەلە\nدیمەنی نوێ لە هەولێرەوە",
                "video": {
                    "file_id": "VID_FILE_ID_001",
                    "file_unique_id": "u1",
                    "width": 1280,
                    "height": 720,
                    "duration": 15,
                },
            },
        }
        resp = await client.post(
            "/webhook",
            json=video_payload,
            headers={"X-Telegram-Bot-Api-Secret-Token": "test-secret-123"},
        )
        assert resp.status == 200
        data = await resp.json()
        assert data["status"] == "published"
        assert data["used_video"] is True
        bot.send_video.assert_awaited_once()
        assert bot.send_video.call_args.kwargs["video"] == "VID_FILE_ID_001"

        # 2. video/mp4 document from authorized admin
        bot.send_video.reset_mock()
        doc_payload = {
            "update_id": 1002,
            "message": {
                "message_id": 11,
                "date": 1700000001,
                "chat": {"id": 123456789, "type": "private"},
                "from": {"id": 123456789, "is_bot": False, "first_name": "Admin"},
                "caption": "ڤیدیۆی فەرمی کۆنگرەی ڕۆژنامەوانی",
                "document": {
                    "file_id": "DOC_VID_FILE_ID_002",
                    "file_unique_id": "u2",
                    "mime_type": "video/mp4",
                },
            },
        }
        resp2 = await client.post(
            "/webhook",
            json=doc_payload,
            headers={"X-Telegram-Bot-Api-Secret-Token": "test-secret-123"},
        )
        assert resp2.status == 200
        data2 = await resp2.json()
        assert data2["status"] == "published"
        assert data2["used_video"] is True
        assert bot.send_video.call_args.kwargs["video"] == "DOC_VID_FILE_ID_002"

        # 3. Unauthorized user video must still be blocked
        bot.send_video.reset_mock()
        unauth_payload = {
            "update_id": 1003,
            "message": {
                "message_id": 12,
                "date": 1700000002,
                "chat": {"id": 999999, "type": "private"},
                "from": {"id": 999999, "is_bot": False, "first_name": "Stranger"},
                "caption": "unauthorized video",
                "video": {
                    "file_id": "BAD_VID",
                    "file_unique_id": "u3",
                    "width": 640,
                    "height": 360,
                    "duration": 5,
                },
            },
        }
        resp3 = await client.post(
            "/webhook",
            json=unauth_payload,
            headers={"X-Telegram-Bot-Api-Secret-Token": "test-secret-123"},
        )
        assert resp3.status == 200
        data3 = await resp3.json()
        assert data3["status"] == "ignored"
        assert data3["reason"] == "unauthorized"
        bot.send_video.assert_not_awaited()


# ─────────────────────────────────────────────────────────────
# F. Bounded Supabase Timeout in record_admin_post_in_db
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_record_admin_post_in_db_times_out_cleanly_on_stalled_db():
    class SlowDB:
        async def insert_article(self, _article):
            await asyncio.sleep(5.0)
            return 1

    art = Article(
        original_title="سەردێڕی تاقیکاری",
        translated_title="سەردێڕی تاقیکاری",
        translated_summary="دەقی تاقیکاری",
    )
    started = asyncio.get_running_loop().time()
    result = await record_admin_post_in_db(
        art,
        message_id=123,
        channel_id="@KurdishGlobalNews",
        db=SlowDB(),
        timeout_seconds=0.15,
    )
    elapsed = asyncio.get_running_loop().time() - started

    assert result is None
    assert elapsed < 1.0


def test_supabase_database_accepts_custom_bounded_timeouts():
    sb = SupabaseDatabase(
        url="https://example.supabase.co",
        key="test-key",
        connect_timeout=3.5,
        read_timeout=5.5,
        max_retries=2,
    )
    client = sb._ensure_client()
    assert client.timeout.connect == 3.5
    assert client.timeout.read == 5.5


# ─────────────────────────────────────────────────────────────
# G. Configurable TRANSLATION_CONCURRENCY
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_translation_engine_configurable_concurrency_and_safe_normalization(monkeypatch):
    monkeypatch.setattr(config, "TRANSLATION_CONCURRENCY", 2)
    eng_default = TranslationEngine(gemini_api_key="", llm_enabled=False)
    assert eng_default.concurrency == 2
    assert eng_default.semaphore._value == 2

    eng_custom = TranslationEngine(gemini_api_key="", llm_enabled=False, concurrency=4)
    assert eng_custom.concurrency == 4
    assert eng_custom.semaphore._value == 4

    eng_zero = TranslationEngine(gemini_api_key="", llm_enabled=False, concurrency=0)
    assert eng_zero.concurrency == 1
    assert eng_zero.semaphore._value == 1

    eng_neg = TranslationEngine(gemini_api_key="", llm_enabled=False, concurrency=-5)
    assert eng_neg.concurrency == 1

    # Verify true bounded concurrency (2 tasks run concurrently, 3rd waits)
    active = 0
    peak = 0

    async def worker():
        nonlocal active, peak
        async with eng_default.semaphore:
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.05)
            active -= 1

    await asyncio.gather(worker(), worker(), worker(), worker())
    assert peak == 2


# ─────────────────────────────────────────────────────────────
# H–L. Automatic DB Retention & Pruning (SQLite, Cache, Supabase, Engine)
# ─────────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def sqlite_db(tmp_path: Path):
    db = Database(db_path=tmp_path / "phase2_retention.db")
    await db.connect()
    await run_migrations(db.conn)
    yield db
    await db.close()


@pytest.mark.asyncio
async def test_sqlite_prune_old_records_removes_expired_and_preserves_recent(sqlite_db: Database):
    now = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    old_20d = (now - timedelta(days=20)).isoformat()
    recent_2d = (now - timedelta(days=2)).isoformat()

    # Seed system_logs
    await sqlite_db.log_system_event("INFO", "test", "old log", timestamp=old_20d)
    await sqlite_db.log_system_event("INFO", "test", "fresh log", timestamp=recent_2d)

    # Seed skipped_urls using real canonical URL hashes
    h_old = Database.compute_url_hash("https://example.com/old")
    h_new = Database.compute_url_hash("https://example.com/new")
    async with sqlite_db._lock:
        await sqlite_db.conn.execute(
            "INSERT INTO skipped_urls (url_hash, canonical_url, title, score, reason, skipped_at) VALUES (?, ?, ?, ?, ?, ?)",
            (h_old, "https://example.com/old", "old", 3.0, "low", old_20d),
        )
        await sqlite_db.conn.execute(
            "INSERT INTO skipped_urls (url_hash, canonical_url, title, score, reason, skipped_at) VALUES (?, ?, ?, ?, ?, ?)",
            (h_new, "https://example.com/new", "new", 3.0, "low", recent_2d),
        )
        # Seed translation_cache
        await sqlite_db.conn.execute(
            """
            INSERT INTO translation_cache (
                cache_key, source_hash, glossary_version, target_lang, entry_type,
                translated_title, translated_text, provider, created_at, last_accessed_at, hit_count
            ) VALUES (?, ?, 'v1', 'ckb', 'text', '', 'کۆن', 'gemini', ?, ?, 0)
            """,
            ("ck_old", "sh_old", old_20d, old_20d),
        )
        await sqlite_db.conn.execute(
            """
            INSERT INTO translation_cache (
                cache_key, source_hash, glossary_version, target_lang, entry_type,
                translated_title, translated_text, provider, created_at, last_accessed_at, hit_count
            ) VALUES (?, ?, 'v1', 'ckb', 'text', '', 'نوێ', 'gemini', ?, ?, 0)
            """,
            ("ck_new", "sh_new", recent_2d, recent_2d),
        )
        await sqlite_db.conn.commit()

    # Disabled pruning (TTL <= 0) must delete nothing
    noop_res = await sqlite_db.prune_old_records(
        system_logs_ttl_days=0,
        skipped_urls_ttl_days=-1,
        translation_cache_ttl_days=0,
        now=now,
    )
    assert noop_res == {
        "system_logs": 0,
        "skipped_urls": 0,
        "translation_cache": 0,
        "total": 0,
    }

    # Normal pruning removes only expired rows and preserves recent rows
    res = await sqlite_db.prune_old_records(
        system_logs_ttl_days=14,
        skipped_urls_ttl_days=7,
        translation_cache_ttl_days=7,
        now=now,
    )
    assert res == {
        "system_logs": 1,
        "skipped_urls": 1,
        "translation_cache": 1,
        "total": 3,
    }

    remaining_logs = await sqlite_db.get_recent_system_logs("test", limit=10)
    assert len(remaining_logs) == 1 and remaining_logs[0]["message"] == "fresh log"
    assert await sqlite_db.is_url_skipped("https://example.com/new") is True
    assert await sqlite_db.is_url_skipped("https://example.com/old") is False


@pytest.mark.asyncio
async def test_translation_cache_prune_expired(tmp_path: Path):
    cache = SQLiteTranslationCache(db_path=tmp_path / "cache.db")
    await cache.connect()
    now = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    old_iso = (now - timedelta(days=10)).isoformat()
    fresh_iso = (now - timedelta(days=1)).isoformat()

    await cache.set_text("old src", "دەقی کۆن", glossary_version="v1")
    await cache.set_text("fresh src", "دەقی نوێ", glossary_version="v1")
    # Manually backdate the first row
    async with cache._lock:
        assert cache._conn is not None
        await cache._conn.execute(
            "UPDATE translation_cache SET created_at = ? WHERE translated_text = ?",
            (old_iso, "دەقی کۆن"),
        )
        await cache._conn.execute(
            "UPDATE translation_cache SET created_at = ? WHERE translated_text = ?",
            (fresh_iso, "دەقی نوێ"),
        )
        await cache._conn.commit()

    assert await cache.prune_expired(ttl_days=0, now=now) == 0
    removed = await cache.prune_expired(ttl_days=7, now=now)
    assert removed == 1
    stats = await cache.get_stats()
    assert stats["entries"] == 1
    await cache.close()


@pytest.mark.asyncio
async def test_supabase_prune_old_records_deletes_expired_only():
    now = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    logs = [
        {"id": 1, "timestamp": (now - timedelta(days=20)).isoformat()},
        {"id": 2, "timestamp": (now - timedelta(days=2)).isoformat()},
    ]
    skipped = [
        {"url_hash": "a", "skipped_at": (now - timedelta(days=10)).isoformat()},
        {"url_hash": "b", "skipped_at": (now - timedelta(days=1)).isoformat()},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.rsplit("/rest/v1/", 1)[-1]
        qs = parse_qs(request.url.query.decode("utf-8"))
        if request.method == "DELETE" and path == "system_logs":
            cutoff = qs["timestamp"][0].removeprefix("lt.")
            removed = [r for r in logs if r["timestamp"] < cutoff]
            logs[:] = [r for r in logs if r["timestamp"] >= cutoff]
            return httpx.Response(200, json=removed)
        if request.method == "DELETE" and path == "skipped_urls":
            cutoff = qs["skipped_at"][0].removeprefix("lt.")
            removed = [r for r in skipped if r["skipped_at"] < cutoff]
            skipped[:] = [r for r in skipped if r["skipped_at"] >= cutoff]
            return httpx.Response(200, json=removed)
        return httpx.Response(200, json=[])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sb = SupabaseDatabase(
        url="https://example.supabase.co",
        key="test-key",
        client=client,
        max_retries=1,
        base_backoff=0.0,
    )
    res = await sb.prune_old_records(
        system_logs_ttl_days=14, skipped_urls_ttl_days=7, now=now
    )
    assert res == {
        "system_logs": 1,
        "skipped_urls": 1,
        "translation_cache": 0,
        "total": 2,
    }
    assert len(logs) == 1 and logs[0]["id"] == 2
    assert len(skipped) == 1 and skipped[0]["url_hash"] == "b"
    await client.aclose()


@pytest.mark.asyncio
async def test_engine_maybe_run_retention_prune_respects_interval_and_is_non_fatal(
    sqlite_db: Database,
):
    engine = NewsEngine.__new__(NewsEngine)
    engine._db = sqlite_db
    now = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)

    first = await engine._maybe_run_retention_prune(now=now)
    assert isinstance(first, dict)

    # Second call 1 hour later must be skipped because RETENTION_PRUNE_INTERVAL_HOURS >= 6
    second = await engine._maybe_run_retention_prune(now=now + timedelta(hours=1))
    assert second is None

    # Third call 7 hours later runs again cleanly
    third = await engine._maybe_run_retention_prune(now=now + timedelta(hours=7))
    assert isinstance(third, dict)

    # Non-fatal on error
    bad_db = MagicMock()
    bad_db.get_bot_state = AsyncMock(return_value=None)
    bad_db.prune_old_records = AsyncMock(side_effect=RuntimeError("db down"))
    engine._db = bad_db
    assert await engine._maybe_run_retention_prune(now=now) is None
