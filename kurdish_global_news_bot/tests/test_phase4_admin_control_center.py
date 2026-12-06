"""
Phase 4 Tests — Interactive Telegram Admin Control Center

Verifies:
- Strict ADMIN_CHAT_ID authorization on all commands AND callback queries + audit logging
- `/status` real DB health check, backend, translator, 24h count, pause state, zero leaked secrets
- `/pause` & `/resume` persistent state + central enforcement blocking ALL automatic publishing
  (including breaking news) without blocking `/resume` or explicit manual admin posting
- `/glossary add`, `/glossary list`, `/glossary delete` persistence in SQLite (Migration 14) & Supabase,
  syntax validation, and dynamic merge with `DEFAULT_SORANI_GLOSSARY` without mutation
- Inline publish confirmation flow (`Publish Normal`, `Publish Breaking`, `Cancel`) across
  `api/webhook.py` and `admin_webhook.py` with persistent server-side state, TTL expiry,
  tamper rejection, non-admin rejection, and idempotency against double-clicks
"""

from __future__ import annotations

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
from telegram import Update

import admin_webhook
import config
from api.webhook import process_webhook_payload
from core.engine import NewsEngine
from core.pipeline import ArticlePipeline
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from processing.sorani_glossary import DEFAULT_SORANI_GLOSSARY, load_glossary_from_db
from storage.database import Database
from storage.migrations import get_db_version, run_migrations
from storage.models import Article
from storage.supabase_db import SupabaseDatabase
from tg_bot.admin_control import (
    AUDIT_COMPONENT,
    BOT_PAUSED_STATE_KEY,
    CB_CANCEL,
    CB_PREFIX,
    CB_PUBLISH_BREAKING,
    CB_PUBLISH_NORMAL,
    PENDING_POST_KEY_PREFIX,
    create_pending_admin_post,
    handle_admin_callback_query,
    handle_admin_command,
    handle_admin_update,
    is_bot_paused,
)


def _make_bot() -> MagicMock:
    bot = MagicMock()
    bot.defaults = None
    bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=900))
    bot.send_photo = AsyncMock(return_value=SimpleNamespace(message_id=901))
    bot.send_video = AsyncMock(return_value=SimpleNamespace(message_id=902))
    bot.edit_message_text = AsyncMock(return_value=True)
    return bot


def _make_message(user_id: int, text: str, chat_type: str = "private", msg_id: int = 10) -> SimpleNamespace:
    return SimpleNamespace(
        message_id=msg_id,
        from_user=SimpleNamespace(id=user_id),
        chat=SimpleNamespace(id=user_id, type=chat_type),
        text=text,
        caption=None,
        photo=None,
        video=None,
        animation=None,
        document=None,
    )


def _make_callback(user_id: int, data: str, chat_type: str = "private") -> SimpleNamespace:
    cb = SimpleNamespace(
        id="cb_1",
        from_user=SimpleNamespace(id=user_id),
        data=data,
        message=SimpleNamespace(
            message_id=55,
            chat=SimpleNamespace(id=user_id, type=chat_type),
        ),
        answer=AsyncMock(),
    )
    return cb


@pytest_asyncio.fixture
async def sqlite_db(tmp_path: Path):
    db = Database(db_path=tmp_path / "phase4.db")
    await db.connect()
    await run_migrations(db.conn)
    yield db
    await db.close()


# ─────────────────────────────────────────────────────────────
# A–C. Authorization, /status & Secret Protection
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_unauthorized_user_blocked_on_commands_and_callbacks_and_audited(sqlite_db: Database):
    bot = _make_bot()
    unauth_msg = _make_message(999999, "/pause")
    res_cmd = await handle_admin_command(bot, unauth_msg, db=sqlite_db, admin_chat_id=111222333)
    assert res_cmd == {"status": "ignored", "reason": "unauthorized"}
    assert await is_bot_paused(sqlite_db) is False
    bot.send_message.assert_not_awaited()

    unauth_cb = _make_callback(999999, f"{CB_PREFIX}{CB_PUBLISH_NORMAL}:abcdef123456")
    res_cb = await handle_admin_callback_query(bot, unauth_cb, db=sqlite_db, admin_chat_id=111222333)
    assert res_cb == {"status": "ignored", "reason": "unauthorized"}
    unauth_cb.answer.assert_awaited_once()

    logs = await sqlite_db.get_recent_system_logs(AUDIT_COMPONENT, limit=10)
    actions = " ".join(l["message"] for l in logs)
    assert "unauthorized_command" in actions
    assert "unauthorized_callback" in actions


@pytest.mark.asyncio
async def test_status_command_health_check_and_zero_leaked_secrets(
    sqlite_db: Database, monkeypatch
):
    monkeypatch.setattr(config, "LLM_API_KEY", "sk-proj-TOPSECRETKEY999999")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "AIzaSyTopSecretGeminiKey12345")
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "123456789:AAH_SecretTelegramBotTokenXYZ")

    # Seed one published article in last 24h
    art = Article(
        canonical_url="https://reuters.com/world/story-24h",
        original_url="https://reuters.com/world/story-24h",
        original_title="Test Story",
        translated_title="هەواڵی تاقیکاری",
        status="PUBLISHED",
        published_at=datetime.now(timezone.utc).isoformat(),
    )
    await sqlite_db.insert_article(art)
    await sqlite_db.upsert_glossary_term("ceasefire", "ئاگربەست", updated_by="111222333")

    bot = _make_bot()
    msg = _make_message(111222333, "/status")
    res = await handle_admin_command(bot, msg, db=sqlite_db, admin_chat_id=111222333)
    assert res["status"] == "ok"
    assert res["db_healthy"] is True
    assert res["backend"] == "SQLite"
    assert res["published_24h"] == 1
    assert res["glossary_count"] == 1

    reply_text = bot.send_message.await_args.kwargs["text"]
    assert "SQLite" in reply_text
    assert "sk-proj-TOPSECRETKEY999999" not in reply_text
    assert "AIzaSyTopSecretGeminiKey12345" not in reply_text
    assert "AAH_SecretTelegramBotTokenXYZ" not in reply_text

    # Degraded DB health check reports warning without crashing or leaking secrets
    bad_db = MagicMock()
    bad_db.get_bot_state = AsyncMock(return_value=False)
    bad_db.get_published_counts_last_24h = AsyncMock(
        side_effect=RuntimeError("conn failed with sk-proj-TOPSECRETKEY999999")
    )
    bad_db.log_system_event = AsyncMock()
    bot.send_message.reset_mock()
    res_bad = await handle_admin_command(bot, msg, db=bad_db, admin_chat_id=111222333)
    assert res_bad["db_healthy"] is False
    bad_reply = bot.send_message.await_args.kwargs["text"]
    assert "sk-proj-TOPSECRETKEY999999" not in bad_reply


# ─────────────────────────────────────────────────────────────
# D–F. /pause & /resume Persistent Enforcement
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_pause_and_resume_enforce_central_publishing_halt_including_breaking(
    sqlite_db: Database, tmp_path: Path
):
    bot = _make_bot()
    admin_id = 111222333

    # 1. /pause persists bot_paused=True
    r_pause = await handle_admin_command(
        bot, _make_message(admin_id, "/pause"), db=sqlite_db, admin_chat_id=admin_id
    )
    assert r_pause["bot_paused"] is True
    assert await sqlite_db.get_bot_state(BOT_PAUSED_STATE_KEY) is True
    assert await is_bot_paused(sqlite_db) is True

    # 2. NewsEngine._discovery_cycle skips completely while paused (sources never fetched)
    engine = NewsEngine.__new__(NewsEngine)
    engine._db = sqlite_db
    engine._metrics = Metrics()
    engine._sources = [MagicMock(enabled=True, name="dummy")]
    engine._fetch_from_source = AsyncMock()
    engine._pipeline = None
    engine._watchdog = None
    await engine._discovery_cycle()
    engine._fetch_from_source.assert_not_awaited()

    # 3. ArticlePipeline._publish_immediately blocks EVEN breaking news while paused
    pub = MagicMock()
    pub.publish_article = AsyncMock(return_value=777)
    pipeline = ArticlePipeline(db=sqlite_db, publisher=pub, health=HealthMonitor(), metrics=Metrics())
    breaking_art = Article(
        id=99,
        canonical_url="https://reuters.com/world/breaking-1",
        original_url="https://reuters.com/world/breaking-1",
        original_title="Major breaking news in Erbil",
        translated_title="هەواڵی بەپەلەی گرنگ لە هەولێر",
        translated_summary="بەرپرسان هەواڵە بەپەلەکەیان لە هەولێر پشتڕاست کردەوە.",
        source_name="Reuters",
        category="kurdistan",
        is_breaking=True,
        importance_score=9.8,
    )
    assert await pipeline._publish_immediately(breaking_art) is False
    pub.publish_article.assert_not_awaited()

    # 4. Manual admin posting STILL works while automatic publishing is paused
    fake_card = tmp_path / "manual_card.jpg"
    fake_card.write_bytes(b"JPG")
    card_gen = MagicMock()
    card_gen.generate_card_file = AsyncMock(return_value=fake_card)
    manual_upd = SimpleNamespace(
        callback_query=None,
        effective_message=_make_message(admin_id, "هەواڵی دەستی ئەدمین لە کاتی وەستاندا"),
    )
    r_manual = await handle_admin_update(
        bot,
        manual_upd,
        db=sqlite_db,
        card_generator=card_gen,
        channel_id="@KurdishGlobalNews",
        admin_chat_id=admin_id,
        confirm_before_publish=False,
    )
    assert r_manual["status"] == "published"

    # 5. /resume clears bot_paused=False
    r_resume = await handle_admin_command(
        bot, _make_message(admin_id, "/resume"), db=sqlite_db, admin_chat_id=admin_id
    )
    assert r_resume["bot_paused"] is False
    assert await is_bot_paused(sqlite_db) is False


# ─────────────────────────────────────────────────────────────
# G–I. /glossary Persistence (SQLite & Supabase) & Dynamic Merging
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_glossary_commands_and_dynamic_merge_without_mutating_defaults(sqlite_db: Database):
    assert await get_db_version(sqlite_db.conn) >= 14
    orig_defaults = dict(DEFAULT_SORANI_GLOSSARY)
    bot = _make_bot()
    admin_id = 111222333

    # Invalid syntax rejected cleanly
    bad = await handle_admin_command(
        bot, _make_message(admin_id, "/glossary add no_equals_sign"), db=sqlite_db, admin_chat_id=admin_id
    )
    assert bad["status"] == "rejected"

    # Add & upsert custom term
    add1 = await handle_admin_command(
        bot, _make_message(admin_id, "/glossary add Deterrence=ڕێگریکردنی سەربازی"), db=sqlite_db, admin_chat_id=admin_id
    )
    assert add1["status"] == "ok"
    add2 = await handle_admin_command(
        bot, _make_message(admin_id, "/glossary add deterrence=بەرپەرچدانەوە"), db=sqlite_db, admin_chat_id=admin_id
    )
    assert add2["status"] == "ok"

    listed = await handle_admin_command(
        bot, _make_message(admin_id, "/glossary list"), db=sqlite_db, admin_chat_id=admin_id
    )
    assert listed["status"] == "ok"
    assert listed["terms"] == {"deterrence": "بەرپەرچدانەوە"}

    # Dynamic merge loads DB terms, updates glossary version, and does NOT mutate defaults
    merged = await load_glossary_from_db(sqlite_db)
    assert merged.terms["deterrence"] == "بەرپەرچدانەوە"
    assert "ceasefire" in merged.terms
    assert DEFAULT_SORANI_GLOSSARY == orig_defaults

    # Pipeline refresh updates translator glossary dynamically
    pipeline = ArticlePipeline(
        db=sqlite_db, publisher=MagicMock(), health=HealthMonitor(), metrics=Metrics()
    )
    await pipeline.refresh_glossary_from_db()
    assert pipeline._translator._glossary.terms["deterrence"] == "بەرپەرچدانەوە"
    assert pipeline._translator._gemini_provider._glossary.terms["deterrence"] == "بەرپەرچدانەوە"

    # Delete term
    deleted = await handle_admin_command(
        bot, _make_message(admin_id, "/glossary delete deterrence"), db=sqlite_db, admin_chat_id=admin_id
    )
    assert deleted["removed"] is True
    assert await sqlite_db.get_glossary_terms() == {}


@pytest.mark.asyncio
async def test_supabase_glossary_terms_crud():
    table: dict[str, dict[str, Any]] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.rsplit("/rest/v1/", 1)[-1]
        qs = parse_qs(request.url.query.decode("utf-8"))
        if path != "glossary_terms":
            return httpx.Response(200, json=[])
        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            table[body["term_key"]] = body
            return httpx.Response(201, json=[body])
        if request.method == "GET":
            return httpx.Response(200, json=sorted(table.values(), key=lambda r: r["term_key"]))
        if request.method == "DELETE":
            tk = qs["term_key"][0].removeprefix("eq.")
            removed = [table.pop(tk)] if tk in table else []
            return httpx.Response(200, json=removed)
        return httpx.Response(200, json=[])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sb = SupabaseDatabase(
        url="https://example.supabase.co", key="test-key", client=client, max_retries=1, base_backoff=0.0
    )
    await sb.upsert_glossary_term("Airspace", "ئاسمانی وڵات", updated_by="111")
    assert await sb.get_glossary_terms() == {"Airspace": "ئاسمانی وڵات"}
    assert await sb.delete_glossary_term("airspace") is True
    assert await sb.get_glossary_terms() == {}
    await client.aclose()


# ─────────────────────────────────────────────────────────────
# J. Inline Confirmation Flow (Normal / Breaking / Cancel / Expiry / Idempotency)
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_inline_confirmation_publish_normal_breaking_cancel_idempotency_and_expiry(
    sqlite_db: Database, tmp_path: Path
):
    bot = _make_bot()
    admin_id = 111222333
    fake_card = tmp_path / "confirm_card.jpg"
    fake_card.write_bytes(b"JPEG")
    card_gen = MagicMock()
    card_gen.generate_card_file = AsyncMock(return_value=fake_card)

    # 1. Create pending post -> check inline buttons & compact callback_data (no text leaked)
    r_pend = await create_pending_admin_post(
        bot,
        _make_message(admin_id, "کۆبوونەوەی ئەنجوومەنی وەزیران لە هەولێر"),
        db=sqlite_db,
        admin_chat_id=admin_id,
    )
    assert r_pend["status"] == "pending_confirmation"
    tok1 = r_pend["pending_id"]
    kb = bot.send_message.await_args.kwargs["reply_markup"]
    cb_values = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert cb_values == [
        f"{CB_PREFIX}{CB_PUBLISH_NORMAL}:{tok1}",
        f"{CB_PREFIX}{CB_PUBLISH_BREAKING}:{tok1}",
        f"{CB_PREFIX}{CB_CANCEL}:{tok1}",
    ]
    assert all(len(v) <= 32 for v in cb_values)

    # 2. Confirm Breaking publish
    cb_brk = _make_callback(admin_id, f"{CB_PREFIX}{CB_PUBLISH_BREAKING}:{tok1}")
    r_pub = await handle_admin_callback_query(
        bot,
        cb_brk,
        db=sqlite_db,
        card_generator=card_gen,
        channel_id="@KurdishGlobalNews",
        admin_chat_id=admin_id,
    )
    assert r_pub["status"] == "published"
    assert r_pub["is_breaking"] is True
    assert bot.send_photo.await_count == 1
    bot.edit_message_text.assert_awaited()

    # 3. Duplicate click on same callback MUST be idempotent (NO second publish!)
    r_dup = await handle_admin_callback_query(
        bot,
        cb_brk,
        db=sqlite_db,
        card_generator=card_gen,
        channel_id="@KurdishGlobalNews",
        admin_chat_id=admin_id,
    )
    assert r_dup["status"] == "already_handled"
    assert bot.send_photo.await_count == 1

    # 4. Cancel flow prevents publishing
    r_pend2 = await create_pending_admin_post(
        bot,
        _make_message(admin_id, "پۆستی هەڵوەشێنراو"),
        db=sqlite_db,
        admin_chat_id=admin_id,
    )
    tok2 = r_pend2["pending_id"]
    r_can = await handle_admin_callback_query(
        bot,
        _make_callback(admin_id, f"{CB_PREFIX}{CB_CANCEL}:{tok2}"),
        db=sqlite_db,
        card_generator=card_gen,
        channel_id="@KurdishGlobalNews",
        admin_chat_id=admin_id,
    )
    assert r_can["status"] == "cancelled"
    assert bot.send_photo.await_count == 1

    # 5. Expired pending post rejected cleanly
    t0 = datetime(2026, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
    r_pend3 = await create_pending_admin_post(
        bot,
        _make_message(admin_id, "پۆستی کات بەسەرچوو"),
        db=sqlite_db,
        admin_chat_id=admin_id,
        ttl_minutes=5,
        now=t0,
    )
    tok3 = r_pend3["pending_id"]
    r_exp = await handle_admin_callback_query(
        bot,
        _make_callback(admin_id, f"{CB_PREFIX}{CB_PUBLISH_NORMAL}:{tok3}"),
        db=sqlite_db,
        card_generator=card_gen,
        channel_id="@KurdishGlobalNews",
        admin_chat_id=admin_id,
        now=t0 + timedelta(minutes=10),
    )
    assert r_exp["status"] == "expired"
    assert bot.send_photo.await_count == 1

    # 6. Tampered callback_data rejected cleanly
    r_bad = await handle_admin_callback_query(
        bot,
        _make_callback(admin_id, "bad:payload"),
        db=sqlite_db,
        admin_chat_id=admin_id,
    )
    assert r_bad["status"] == "rejected"


@pytest.mark.asyncio
async def test_vercel_and_aiohttp_webhooks_route_commands_and_callbacks(
    sqlite_db: Database, tmp_path: Path
):
    bot = _make_bot()
    admin_id = 111222333
    fake_card = tmp_path / "wh_card.jpg"
    fake_card.write_bytes(b"JPG")
    card_gen = MagicMock()
    card_gen.generate_card_file = AsyncMock(return_value=fake_card)

    # Vercel webhook handles /pause command
    pause_payload = {
        "update_id": 5001,
        "message": {
            "message_id": 1,
            "date": 1700000000,
            "chat": {"id": admin_id, "type": "private"},
            "from": {"id": admin_id, "is_bot": False, "first_name": "Admin"},
            "text": "/pause",
        },
    }
    res_v = await process_webhook_payload(
        pause_payload, bot=bot, db=sqlite_db, admin_chat_id=admin_id
    )
    assert res_v["ok"] is True
    assert res_v["bot_paused"] is True

    # aiohttp admin_webhook handles /resume AND pending confirmation + callback_query
    app = admin_webhook.create_webhook_app(
        bot=bot,
        webhook_secret="sec-42",
        card_generator=card_gen,
        channel_id="@KurdishGlobalNews",
        admin_chat_id=admin_id,
        db=sqlite_db,
        confirm_before_publish=True,
    )
    from aiohttp.test_utils import TestClient, TestServer

    async with TestServer(app) as server, TestClient(server) as client:
        # /resume via aiohttp webhook
        resume_resp = await client.post(
            "/webhook",
            json={
                "update_id": 5002,
                "message": {
                    "message_id": 2,
                    "date": 1700000001,
                    "chat": {"id": admin_id, "type": "private"},
                    "from": {"id": admin_id, "is_bot": False, "first_name": "Admin"},
                    "text": "/resume",
                },
            },
            headers={"X-Telegram-Bot-Api-Secret-Token": "sec-42"},
        )
        assert resume_resp.status == 200
        assert (await resume_resp.json())["bot_paused"] is False

        # Manual post creates pending confirmation
        post_resp = await client.post(
            "/webhook",
            json={
                "update_id": 5003,
                "message": {
                    "message_id": 3,
                    "date": 1700000002,
                    "chat": {"id": admin_id, "type": "private"},
                    "from": {"id": admin_id, "is_bot": False, "first_name": "Admin"},
                    "text": "هەواڵی ئاسایی لە سلێمانی",
                },
            },
            headers={"X-Telegram-Bot-Api-Secret-Token": "sec-42"},
        )
        assert post_resp.status == 200
        post_json = await post_resp.json()
        assert post_json["status"] == "pending_confirmation"
        token = post_json["pending_id"]

        # Callback confirms Publish Normal
        cb_resp = await client.post(
            "/webhook",
            json={
                "update_id": 5004,
                "callback_query": {
                    "id": "cb_normal_1",
                    "from": {"id": admin_id, "is_bot": False, "first_name": "Admin"},
                    "chat_instance": "ci_1",
                    "data": f"{CB_PREFIX}{CB_PUBLISH_NORMAL}:{token}",
                    "message": {
                        "message_id": 4,
                        "date": 1700000003,
                        "chat": {"id": admin_id, "type": "private"},
                        "text": "preview",
                    },
                },
            },
            headers={"X-Telegram-Bot-Api-Secret-Token": "sec-42"},
        )
        assert cb_resp.status == 200
        cb_json = await cb_resp.json()
        assert cb_json["status"] == "published"
        assert cb_json["is_breaking"] is False


def test_phase4_sql_migration_file_exists_and_is_idempotent():
    sql_path = Path(__file__).resolve().parent.parent / "storage" / "sql" / "003_phase4_admin_control_center.sql"
    assert sql_path.is_file()
    sql = sql_path.read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS glossary_terms" in sql
    assert "CREATE INDEX IF NOT EXISTS idx_glossary_terms_updated_at" in sql


# ─────────────────────────────────────────────────────────────
# K. Vercel Read-Only Filesystem (/var/task) Protection Tests
# ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_open_control_db_prefers_supabase_when_configured_via_config_or_env(monkeypatch):
    from tg_bot.admin_control import _open_control_db

    monkeypatch.setattr(config, "SUPABASE_URL", "")
    monkeypatch.setattr(config, "SUPABASE_KEY", "")
    monkeypatch.setenv("SUPABASE_URL", "https://live-env.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "live-env-service-role-key")

    db, owns = await _open_control_db(None)
    try:
        assert owns is True
        assert isinstance(db, SupabaseDatabase)
        assert db.url == "https://live-env.supabase.co"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_readonly_var_task_filesystem_falls_back_to_writable_temp_and_never_crashes_status(
    monkeypatch, tmp_path: Path
):
    import errno
    import tempfile
    from tg_bot.admin_control import _open_control_db

    # Redirect temp root to pytest tmp_path so test stays isolated and clean
    writable_tmp = tmp_path / "vercel_tmp"
    writable_tmp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(writable_tmp))
    monkeypatch.setattr(config, "SUPABASE_URL", "")
    monkeypatch.setattr(config, "SUPABASE_KEY", "")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("VERCEL_ENV", raising=False)
    monkeypatch.setattr(config, "DATABASE_PATH", "/var/task/data/news_bot.db")

    real_mkdir = Path.mkdir

    def fake_mkdir(self: Path, *args, **kwargs):
        if "var" in self.parts and "task" in self.parts:
            raise OSError(errno.EROFS, "Read-only file system", str(self))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fake_mkdir)

    # 1. Database.connect() catches errno 30 on /var/task/data and falls back to writable tmp
    db = Database(db_path="/var/task/data/news_bot.db")
    await db.connect()
    try:
        assert db._used_temp_fallback is True
        assert str(writable_tmp) in db.db_path
        assert Path(db.db_path).exists()
    finally:
        await db.close()

    # 2. With VERCEL=1, _open_control_db() and /status succeed cleanly without HTTP 500
    monkeypatch.setenv("VERCEL", "1")
    ctrl_db, owns = await _open_control_db(None)
    try:
        assert owns is True
        assert str(writable_tmp) in ctrl_db.db_path
    finally:
        await ctrl_db.close()

    bot = _make_bot()
    admin_id = 111222333
    res = await handle_admin_command(
        bot,
        _make_message(admin_id, "/status"),
        db=None,
        admin_chat_id=admin_id,
    )
    assert res["status"] == "ok"
    assert res["db_healthy"] is True
    assert any("/tmp" in w for w in res["warnings"])
    bot.send_message.assert_awaited_once()

    # 3. Even if _open_control_db raises errno 30 directly, /status returns degraded 200 cleanly
    async def fail_open_db(_db=None):
        raise OSError(errno.EROFS, "Read-only file system", "/var/task/data")

    monkeypatch.setattr("tg_bot.admin_control._open_control_db", fail_open_db)
    bot.send_message.reset_mock()
    degraded = await handle_admin_command(
        bot,
        _make_message(admin_id, "/status"),
        db=None,
        admin_chat_id=admin_id,
    )
    assert degraded["status"] == "ok"
    assert degraded["db_healthy"] is False
    assert any("Read-only file system" in w for w in degraded["warnings"])
    bot.send_message.assert_awaited_once()
