"""
Kurdish Global News Bot — Interactive Telegram Admin Control Center

Provides secure, audited admin commands and inline publish confirmations across
both Vercel serverless webhooks (`api/webhook.py`) and aiohttp/polling (`admin_webhook.py`):
  - Strict `ADMIN_CHAT_ID` verification for ALL commands and callback queries
  - `/status`  : Real DB health check, backend, active translator, 24h UTC count, pause state
  - `/pause`   : Persist `bot_paused=True` in DB state store (blocks automatic publishing)
  - `/resume`  : Persist `bot_paused=False` in DB state store
  - `/glossary add <term>=<زاراوە>` & `/glossary list` (and `/glossary delete <term>`)
  - Inline Publish Confirmation (`📰 Publish Normal`, `🔴 Publish Breaking`, `❌ Cancel`)
    backed by server-side persistent `bot_state` pending records (serverless-safe,
    admin-scoped, TTL-expiring, and idempotent against duplicate clicks)
  - Secret-redacted audit trail recorded in `system_logs` (`component="admin_audit"`)
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import errno
import html
import logging
import os
from pathlib import Path
import secrets
import tempfile
from typing import Any, Optional

from telegram import Bot, CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from telegram.constants import ParseMode

import config
from monitoring.watchdog import redact_secrets
from storage.utils import parse_utc_timestamp
from tg_bot.admin_poster import (
    _parse_int_id,
    _reply_admin,
    build_admin_article,
    extract_admin_video_file_id,
    is_authorized_admin_message,
    publish_admin_manual_post,
)

logger = logging.getLogger("tg_bot.admin_control")

BOT_PAUSED_STATE_KEY = "bot_paused"
PENDING_POST_KEY_PREFIX = "pending_admin_post:"
AUDIT_COMPONENT = "admin_audit"

CB_PREFIX = "adm:"
CB_PUBLISH_NORMAL = "pub"
CB_PUBLISH_BREAKING = "brk"
CB_CANCEL = "can"

_MAX_TELEGRAM_TEXT_LEN = 4000


async def is_bot_paused(db: Any) -> bool:
    """
    Return True ONLY when `bot_paused` is explicitly persisted as `True` in DB state.
    Safe against mocked/uninitialized DBs (non-bool values default to False).
    """
    if db is None or not hasattr(db, "get_bot_state"):
        return False
    try:
        val = await db.get_bot_state(BOT_PAUSED_STATE_KEY, default=False)
        return val is True
    except Exception as exc:
        logger.warning("Failed reading bot_paused state (defaulting to active): %s", redact_secrets(str(exc))[:160])
        return False


def is_authorized_admin_callback(
    callback_query: Optional[CallbackQuery],
    admin_chat_id: Any = None,
) -> bool:
    """
    Strictly verify that an inline callback query originates from `ADMIN_CHAT_ID`
    in a private chat. Any other user or missing ID is rejected.
    """
    if callback_query is None:
        return False

    target_id = _parse_int_id(
        admin_chat_id if admin_chat_id is not None else config.ADMIN_CHAT_ID
    )
    if target_id is None:
        return False

    from_user = getattr(callback_query, "from_user", None)
    if from_user is None or getattr(from_user, "id", None) is None:
        return False
    try:
        sender_id = int(from_user.id)
    except (TypeError, ValueError):
        return False
    if sender_id != target_id:
        return False

    msg = getattr(callback_query, "message", None)
    chat = getattr(msg, "chat", None) if msg is not None else None
    chat_type = getattr(chat, "type", None) if chat is not None else None
    if chat_type is not None and str(chat_type).lower() != "private":
        return False

    return True


def _resolve_supabase_credentials() -> tuple[str, str]:
    """Read Supabase URL & key from config (falling back to live env vars if set dynamically)."""
    url = (str(getattr(config, "SUPABASE_URL", "") or "") or os.getenv("SUPABASE_URL", "")).strip().rstrip("/")
    key = (str(getattr(config, "SUPABASE_KEY", "") or "") or os.getenv("SUPABASE_KEY", "")).strip()
    return url, key


def _is_readonly_serverless_env() -> bool:
    return bool(
        os.getenv("VERCEL")
        or os.getenv("VERCEL_ENV")
        or os.getenv("AWS_LAMBDA_FUNCTION_NAME")
    )


async def _open_control_db(db: Any = None) -> tuple[Any, bool]:
    """
    Return `(db_instance, owns_db)`.
    Always prefers `SupabaseDatabase` with bounded timeouts whenever `SUPABASE_URL`
    and `SUPABASE_KEY` are configured. When falling back to local SQLite in a
    read-only serverless environment (e.g. Vercel `/var/task`, errno 30), uses a
    writable temporary path under `tempfile.gettempdir()` (`/tmp/...`) cleanly.
    """
    if db is not None:
        return db, False

    sb_url, sb_key = _resolve_supabase_credentials()
    if sb_url and sb_key:
        from storage.supabase_db import SupabaseDatabase

        sb = SupabaseDatabase(
            url=sb_url,
            key=sb_key,
            max_retries=int(getattr(config, "ADMIN_DB_MAX_RETRIES", 2)),
            base_backoff=0.25,
            connect_timeout=float(getattr(config, "ADMIN_DB_CONNECT_TIMEOUT_SECONDS", 4.0)),
            read_timeout=float(getattr(config, "ADMIN_DB_READ_TIMEOUT_SECONDS", 6.0)),
        )
        await sb.connect()
        return sb, True

    from storage.database import Database
    from storage.migrations import run_migrations

    sqlite_path = str(getattr(config, "DATABASE_PATH", "data/news_bot.db"))
    if _is_readonly_serverless_env() and sqlite_path != ":memory:":
        sqlite_name = Path(sqlite_path).name or "news_bot.db"
        sqlite_path = str(Path(tempfile.gettempdir()) / "kurdish_global_news_bot" / sqlite_name)

    local_db = Database(db_path=sqlite_path)
    try:
        await local_db.connect()
    except OSError as exc:
        if exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM):
            fallback_path = str(Path(tempfile.gettempdir()) / "kurdish_global_news_bot" / "news_bot.db")
            if fallback_path != local_db.db_path:
                local_db = Database(db_path=fallback_path)
                await local_db.connect()
            else:
                raise
        else:
            raise
    if getattr(local_db, "conn", None) is not None:
        await run_migrations(local_db.conn)
    return local_db, True


async def _close_control_db(db: Any, owns_db: bool) -> None:
    if owns_db and db is not None:
        try:
            await asyncio.wait_for(db.close(), timeout=2.0)
        except Exception:
            pass


async def record_admin_audit(
    db: Any,
    *,
    action: str,
    actor_id: Any,
    details: str = "",
    level: str = "INFO",
) -> None:
    """Record a secret-redacted admin audit entry in `system_logs`."""
    if db is None or not hasattr(db, "log_system_event"):
        return
    try:
        safe_details = redact_secrets(details or "")[:500]
        msg = f"action={action} actor={actor_id}"
        if safe_details:
            msg = f"{msg} details={safe_details}"
        await db.log_system_event(
            level=level,
            component=AUDIT_COMPONENT,
            message=redact_secrets(msg)[:1500],
        )
    except Exception as exc:
        logger.debug("Admin audit log skipped: %s", redact_secrets(str(exc))[:140])


def _detect_active_translator_label() -> str:
    """Describe active translation backend & model without ever exposing any API key."""
    llm_enabled = bool(getattr(config, "LLM_TRANSLATOR_ENABLED", True))
    provider_mode = str(getattr(config, "LLM_PROVIDER", "auto") or "auto").strip().lower()
    has_llm_key = bool(str(getattr(config, "LLM_API_KEY", "") or "").strip())
    has_base_url = bool(str(getattr(config, "LLM_BASE_URL", "") or "").strip())
    has_gemini_key = bool(str(getattr(config, "GEMINI_API_KEY", "") or "").strip())
    model_name = str(
        getattr(config, "LLM_MODEL", "") or getattr(config, "GEMINI_MODEL", "gemini-3.5-flash-lite")
    ).strip()

    if not llm_enabled:
        return "Google Translate (LLM ناچالاکە)"
    if has_llm_key and (
        provider_mode in ("openai", "openai_compatible")
        or (provider_mode == "auto" and has_base_url)
    ):
        return f"OpenAI-Compatible LLM ({model_name})"
    if has_gemini_key or has_llm_key:
        return f"Gemini LLM ({model_name})"
    return "Google Translate Fallback (کلیلی LLM نییە)"


def _db_backend_label(db: Any) -> str:
    if db is None:
        return "پەیوەندی نەکرا (Unavailable)"
    from storage.supabase_db import SupabaseDatabase

    if isinstance(db, SupabaseDatabase):
        return "Supabase (PostgreSQL)"
    if getattr(db, "_used_temp_fallback", False) or _is_readonly_serverless_env():
        return "SQLite (کاتی /tmp)"
    return "SQLite"


def _build_confirm_keyboard(token: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "📰 بڵاوکردنەوەی ئاسایی",
                    callback_data=f"{CB_PREFIX}{CB_PUBLISH_NORMAL}:{token}",
                ),
                InlineKeyboardButton(
                    "🔴 بڵاوکردنەوەی بەپەلە",
                    callback_data=f"{CB_PREFIX}{CB_PUBLISH_BREAKING}:{token}",
                ),
            ],
            [
                InlineKeyboardButton(
                    "❌ هەڵوەشاندنەوە",
                    callback_data=f"{CB_PREFIX}{CB_CANCEL}:{token}",
                )
            ],
        ]
    )


def parse_admin_command(raw_text: str) -> tuple[str, str]:
    """
    Parse `/command@BotName args...` into `(command_lower, args_str)`.
    Returns `("", "")` if text is not a slash command.
    """
    text = (raw_text or "").strip()
    if not text.startswith("/"):
        return "", ""
    parts = text.split(None, 1)
    cmd_token = parts[0].split("@", 1)[0].strip().lower()
    args = parts[1].strip() if len(parts) > 1 else ""
    return cmd_token, args


async def handle_status_command(
    bot: Bot,
    message: Message,
    *,
    db: Any = None,
) -> dict[str, Any]:
    """Handle `/status` with real DB health check, backend, translator, 24h count & pause state."""
    actor_id = getattr(getattr(message, "from_user", None), "id", None)
    target_db: Any = None
    owns_db = False
    warnings: list[str] = []
    db_healthy = True
    paused = False
    published_24h = 0
    glossary_count = 0
    backend = "پەیوەندی نەکرا (Unavailable)"

    try:
        try:
            target_db, owns_db = await _open_control_db(db)
            backend = _db_backend_label(target_db)
            if getattr(target_db, "_used_temp_fallback", False) or (
                _is_readonly_serverless_env() and "SQLite" in backend
            ):
                warnings.append("داتابەیسی کاتیی /tmp کاردەکات (SUPABASE_URL یان SUPABASE_KEY دانەنراوە)")

            paused = await is_bot_paused(target_db)
            if hasattr(target_db, "get_published_counts_last_24h"):
                _, total_24h = await target_db.get_published_counts_last_24h()
                published_24h = int(total_24h or 0)
            elif hasattr(target_db, "get_stats"):
                stats = await target_db.get_stats()
                published_24h = int((stats or {}).get("published", 0) or 0)
            if hasattr(target_db, "get_glossary_terms"):
                terms = await target_db.get_glossary_terms()
                if isinstance(terms, dict):
                    glossary_count = len(terms)
        except Exception as exc:
            db_healthy = False
            warnings.append(f"کێشەی پەیوەندی داتابەیس: {redact_secrets(str(exc))[:120]}")

        translator_label = _detect_active_translator_label()
        if not bool(getattr(config, "AUTO_PUBLISH", True)):
            warnings.append("AUTO_PUBLISH ناچالاکە")

        overall = (
            "⚠️ دۆخی لاواز (کێشەی داتابەیس)"
            if not db_healthy
            else ("⏸️ وەستێنراوە (Paused)" if paused else "✅ چالاک و ئامادەیە")
        )
        lines = [
            "📊 دۆخی سیستەمی Kurdish Global News",
            "━━━━━━━━━━━━━━━",
            f"• دۆخی گشتی: {overall}",
            f"• بڵاوکردنەوەی خۆکار: {'⏸️ وەستێنراوە' if paused else '▶️ چالاک'}",
            f"• بنکەدراوە: {backend} ({'✅ تەندروست' if db_healthy else '❌ هەڵە'})",
            f"• بزوێنەری وەرگێڕان: {translator_label}",
            f"• بڵاوکراوەکانی ٢٤ کاتژمێری ڕابردوو (UTC): {published_24h}",
            f"• زاراوە تایبەتەکانی فەرهەنگۆک: {glossary_count}",
        ]
        if warnings:
            lines.append("⚠️ ئاگادارکردنەوەکان:")
            for w in warnings:
                lines.append(f"  - {redact_secrets(w)}")

        reply_text = redact_secrets("\n".join(lines))
        await record_admin_audit(
            target_db,
            action="status",
            actor_id=actor_id,
            details=f"healthy={db_healthy} paused={paused} published_24h={published_24h}",
        )
        await _reply_admin(bot, message, reply_text)
        return {
            "status": "ok",
            "command": "/status",
            "db_healthy": db_healthy,
            "backend": backend,
            "paused": paused,
            "published_24h": published_24h,
            "translator": translator_label,
            "glossary_count": glossary_count,
            "warnings": warnings,
        }
    finally:
        await _close_control_db(target_db, owns_db)


async def handle_pause_resume_command(
    bot: Bot,
    message: Message,
    *,
    pause: bool,
    db: Any = None,
) -> dict[str, Any]:
    """Handle `/pause` and `/resume` persisting `bot_paused` in DB state store."""
    actor_id = getattr(getattr(message, "from_user", None), "id", None)
    target_db, owns_db = await _open_control_db(db)
    try:
        await target_db.set_bot_state(BOT_PAUSED_STATE_KEY, bool(pause))
        action = "pause" if pause else "resume"
        await record_admin_audit(
            target_db,
            action=action,
            actor_id=actor_id,
            details=f"bot_paused={bool(pause)}",
        )
        if pause:
            reply = (
                "⏸️ بڵاوکردنەوەی خۆکار وەستێنرا.\n"
                "بۆت هیچ هەواڵێکی خۆکار بڵاو ناکاتەوە تا فەرمانی /resume بنێریت.\n"
                "(بڵاوکردنەوەی دەستی لەلایەن ئەدمینەوە هێشتا کاردەکات.)"
            )
        else:
            reply = "▶️ بڵاوکردنەوەی خۆکار دووبارە چالاک کرایەوە."
        await _reply_admin(bot, message, reply)
        return {"status": "ok", "command": f"/{action}", "bot_paused": bool(pause)}
    finally:
        await _close_control_db(target_db, owns_db)


async def handle_glossary_command(
    bot: Bot,
    message: Message,
    args: str,
    *,
    db: Any = None,
) -> dict[str, Any]:
    """Handle `/glossary add <term>=<زاراوە>`, `/glossary list`, and `/glossary delete <term>`."""
    actor_id = getattr(getattr(message, "from_user", None), "id", None)
    clean_args = (args or "").strip()
    parts = clean_args.split(None, 1)
    subcmd = parts[0].lower() if parts else ""
    rest = parts[1].strip() if len(parts) > 1 else ""

    usage = (
        "📖 شێوازی بەکارهێنانی فەرمانی فەرهەنگۆک:\n"
        "• /glossary add ceasefire=ئاگربەست\n"
        "• /glossary list\n"
        "• /glossary delete ceasefire"
    )

    if subcmd not in ("add", "list", "delete"):
        await _reply_admin(bot, message, f"⚠️ فەرمانی نادروست.\n\n{usage}")
        return {"status": "rejected", "command": "/glossary", "reason": "invalid_subcommand"}

    target_db, owns_db = await _open_control_db(db)
    try:
        if subcmd == "add":
            if "=" not in rest:
                await _reply_admin(bot, message, f"⚠️ تکایە نیشانەی `=` بەکاربهێنە.\n\n{usage}")
                return {"status": "rejected", "command": "/glossary", "reason": "missing_equals"}
            src_raw, dst_raw = rest.split("=", 1)
            src = src_raw.strip()
            dst = dst_raw.strip()
            if not src or not dst or len(src) > 120 or len(dst) > 160:
                await _reply_admin(
                    bot,
                    message,
                    "⚠️ زاراوەکە یان وەرگێڕانە کوردییەکە بەتاڵە یان زۆر درێژە.",
                )
                return {"status": "rejected", "command": "/glossary", "reason": "invalid_term_or_translation"}

            saved = await target_db.upsert_glossary_term(
                src, dst, updated_by=str(actor_id or "")
            )
            await record_admin_audit(
                target_db,
                action="glossary_add",
                actor_id=actor_id,
                details=f"{src}={dst}",
            )
            await _reply_admin(
                bot,
                message,
                f"✅ زاراوە لە فەرهەنگۆکدا تۆمار کرا:\n• {src} ⬅️ {dst}",
            )
            return {"status": "ok", "command": "/glossary", "action": "add", "entry": saved}

        if subcmd == "delete":
            if not rest:
                await _reply_admin(bot, message, f"⚠️ تکایە ناوی زاراوەکە بنووسە.\n\n{usage}")
                return {"status": "rejected", "command": "/glossary", "reason": "missing_term"}
            removed = await target_db.delete_glossary_term(rest)
            await record_admin_audit(
                target_db,
                action="glossary_delete",
                actor_id=actor_id,
                details=f"term={rest} removed={removed}",
            )
            if removed:
                await _reply_admin(bot, message, f"🗑️ زاراوەی `{rest}` لە فەرهەنگۆک سڕایەوە.")
            else:
                await _reply_admin(bot, message, f"ℹ️ زاراوەی `{rest}` لە فەرهەنگۆکی تایبەتدا نەدۆزرایەوە.")
            return {"status": "ok", "command": "/glossary", "action": "delete", "removed": removed}

        # subcmd == "list"
        terms = await target_db.get_glossary_terms()
        await record_admin_audit(
            target_db,
            action="glossary_list",
            actor_id=actor_id,
            details=f"count={len(terms)}",
        )
        if not terms:
            await _reply_admin(
                bot,
                message,
                "📖 هیچ زاراوەیەکی تایبەت تۆمار نەکراوە.\nبۆ زیادکردن بنێرە:\n/glossary add ceasefire=ئاگربەست",
            )
            return {"status": "ok", "command": "/glossary", "action": "list", "terms": {}}

        lines = [f"📖 فەرهەنگۆکی تایبەتی هەواڵ ({len(terms)} زاراوە):"]
        for src, dst in sorted(terms.items(), key=lambda kv: kv[0].lower()):
            lines.append(f"• {src} ⬅️ {dst}")
        full_text = "\n".join(lines)
        if len(full_text) <= _MAX_TELEGRAM_TEXT_LEN:
            await _reply_admin(bot, message, full_text)
        else:
            # Safe chunking under Telegram's 4096-char limit
            chunk: list[str] = []
            chunk_len = 0
            for ln in lines:
                if chunk and chunk_len + len(ln) + 1 > _MAX_TELEGRAM_TEXT_LEN:
                    await _reply_admin(bot, message, "\n".join(chunk))
                    chunk = [ln]
                    chunk_len = len(ln)
                else:
                    chunk.append(ln)
                    chunk_len += len(ln) + 1
            if chunk:
                await _reply_admin(bot, message, "\n".join(chunk))

        return {"status": "ok", "command": "/glossary", "action": "list", "terms": terms}
    finally:
        await _close_control_db(target_db, owns_db)


async def handle_admin_command(
    bot: Bot,
    message: Message,
    *,
    db: Any = None,
    admin_chat_id: Any = None,
) -> dict[str, Any]:
    """Authorize and dispatch admin slash commands (`/status`, `/pause`, `/resume`, `/glossary`)."""
    sender_id = getattr(getattr(message, "from_user", None), "id", None)
    if not is_authorized_admin_message(message, admin_chat_id=admin_chat_id):
        logger.warning("Blocked unauthorized admin command attempt from user_id=%s", sender_id)
        if db is not None:
            await record_admin_audit(
                db,
                action="unauthorized_command",
                actor_id=sender_id,
                details=(getattr(message, "text", "") or "")[:80],
                level="WARNING",
            )
        return {"status": "ignored", "reason": "unauthorized"}

    cmd, args = parse_admin_command(getattr(message, "text", "") or "")
    if cmd == "/status":
        return await handle_status_command(bot, message, db=db)
    if cmd == "/pause":
        return await handle_pause_resume_command(bot, message, pause=True, db=db)
    if cmd == "/resume":
        return await handle_pause_resume_command(bot, message, pause=False, db=db)
    if cmd == "/glossary":
        return await handle_glossary_command(bot, message, args, db=db)

    help_text = (
        "🎛️ فەرمانەکانی ناوەندی کۆنتڕۆڵی ئەدمین:\n"
        "• /status — دۆخی بۆت، داتابەیس و وەرگێڕان\n"
        "• /pause — وەستاندنی بڵاوکردنەوەی خۆکار\n"
        "• /resume — چالاککردنەوەی بڵاوکردنەوەی خۆکار\n"
        "• /glossary add <term>=<زاراوە> — زیادکردنی زاراوە\n"
        "• /glossary list — پیشاندانی لیستی زاراوەکان"
    )
    await _reply_admin(bot, message, help_text)
    return {"status": "ok", "command": cmd or "/help"}


async def create_pending_admin_post(
    bot: Bot,
    message: Message,
    *,
    db: Any = None,
    admin_chat_id: Any = None,
    ttl_minutes: Optional[int] = None,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """
    Store a pending manual admin post server-side in persistent DB `bot_state` and
    reply with an inline confirmation keyboard (`Publish Normal`, `Publish Breaking`, `Cancel`).
    """
    sender_id = getattr(getattr(message, "from_user", None), "id", None)
    if not is_authorized_admin_message(message, admin_chat_id=admin_chat_id):
        logger.warning("Blocked unauthorized pending post attempt from user_id=%s", sender_id)
        return {"status": "ignored", "reason": "unauthorized"}

    video_file_id = extract_admin_video_file_id(message)
    photos = getattr(message, "photo", None)
    photo_file_id = str(photos[-1].file_id) if photos else None
    raw_text = (
        getattr(message, "caption", None)
        or getattr(message, "text", None)
        or ""
    ).strip()
    if not raw_text:
        await _reply_admin(bot, message, "⚠️ تکایە دەق یان سەردێڕ بنێرە لەگەڵ پۆستەکەدا.")
        return {"status": "rejected", "reason": "empty_text"}

    article_preview = build_admin_article(raw_text)
    if not article_preview.translated_title:
        await _reply_admin(bot, message, "⚠️ تکایە دەق یان سەردێڕ بنێرە لەگەڵ پۆستەکەدا.")
        return {"status": "rejected", "reason": "empty_text"}

    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    eff_ttl = max(
        1,
        int(
            ttl_minutes
            if ttl_minutes is not None
            else getattr(config, "ADMIN_PENDING_POST_TTL_MINUTES", 30)
        ),
    )
    expires_at = ref_now + timedelta(minutes=eff_ttl)
    token = secrets.token_hex(6)
    chat_id = getattr(getattr(message, "chat", None), "id", None) or sender_id

    record = {
        "id": token,
        "admin_user_id": int(sender_id),
        "chat_id": int(chat_id),
        "source_message_id": getattr(message, "message_id", None),
        "raw_text": raw_text,
        "photo_file_id": photo_file_id,
        "video_file_id": video_file_id,
        "status": "PENDING",
        "created_at": ref_now.isoformat(),
        "expires_at": expires_at.isoformat(),
        "published_message_id": None,
    }

    target_db, owns_db = await _open_control_db(db)
    try:
        await target_db.set_bot_state(f"{PENDING_POST_KEY_PREFIX}{token}", record)
        await record_admin_audit(
            target_db,
            action="pending_post_created",
            actor_id=sender_id,
            details=f"token={token} has_video={bool(video_file_id)} has_photo={bool(photo_file_id)}",
        )

        media_label = "🎬 ڤیدیۆ" if video_file_id else ("🖼️ وێنە + کارت" if photo_file_id else "📰 کارتی هەواڵ")
        preview_title = html.escape(article_preview.translated_title[:200], quote=False)
        preview_text = (
            "📝 <b>پێشبینینی بڵاوکردنەوە</b>\n"
            "━━━━━━━━━━━━━━━\n"
            f"<b>{preview_title}</b>\n"
            f"• جۆر: {media_label}\n"
            f"• پۆل: {html.escape(article_preview.category, quote=False)}\n\n"
            "تکایە شێوازی بڵاوکردنەوە هەڵبژێرە:"
        )
        await bot.send_message(
            chat_id=chat_id,
            text=preview_text,
            parse_mode=ParseMode.HTML,
            reply_to_message_id=getattr(message, "message_id", None),
            reply_markup=_build_confirm_keyboard(token),
            disable_web_page_preview=True,
        )
        return {
            "status": "pending_confirmation",
            "pending_id": token,
            "expires_at": expires_at.isoformat(),
        }
    finally:
        await _close_control_db(target_db, owns_db)


async def _safe_answer_callback(callback_query: CallbackQuery, text: str, show_alert: bool = False) -> None:
    try:
        answer_fn = getattr(callback_query, "answer", None)
        if callable(answer_fn):
            await answer_fn(text=text[:190], show_alert=show_alert)
    except Exception:
        pass


async def _safe_edit_callback_message(
    bot: Bot,
    callback_query: CallbackQuery,
    text: str,
) -> None:
    msg = getattr(callback_query, "message", None)
    chat_id = getattr(getattr(msg, "chat", None), "id", None) if msg is not None else None
    msg_id = getattr(msg, "message_id", None) if msg is not None else None
    if chat_id is None or msg_id is None:
        return
    try:
        await bot.edit_message_text(
            chat_id=chat_id,
            message_id=msg_id,
            text=text,
            reply_markup=None,
            disable_web_page_preview=True,
        )
    except Exception:
        pass


async def handle_admin_callback_query(
    bot: Bot,
    callback_query: CallbackQuery,
    *,
    db: Any = None,
    card_generator: Any = None,
    formatter: Any = None,
    channel_id: Any = None,
    admin_chat_id: Any = None,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """
    Validate admin callback ownership, payload integrity, expiry, and idempotency,
    then execute Normal Publish, Breaking Publish, or Cancel on a pending post.
    """
    sender_id = getattr(getattr(callback_query, "from_user", None), "id", None)
    if not is_authorized_admin_callback(callback_query, admin_chat_id=admin_chat_id):
        logger.warning("Blocked unauthorized admin callback from user_id=%s", sender_id)
        await _safe_answer_callback(callback_query, "⛔ ڕێگەت پێنەدراوە.", show_alert=True)
        if db is not None:
            await record_admin_audit(
                db,
                action="unauthorized_callback",
                actor_id=sender_id,
                details=str(getattr(callback_query, "data", "") or "")[:64],
                level="WARNING",
            )
        return {"status": "ignored", "reason": "unauthorized"}

    raw_data = str(getattr(callback_query, "data", "") or "").strip()
    if not raw_data.startswith(CB_PREFIX):
        await _safe_answer_callback(callback_query, "⚠️ داواکاری نادروستە.")
        return {"status": "rejected", "reason": "invalid_callback_data"}

    payload = raw_data[len(CB_PREFIX):]
    if ":" not in payload:
        await _safe_answer_callback(callback_query, "⚠️ داواکاری نادروستە.")
        return {"status": "rejected", "reason": "invalid_callback_data"}

    action, token = payload.split(":", 1)
    token = token.strip()
    if action not in (CB_PUBLISH_NORMAL, CB_PUBLISH_BREAKING, CB_CANCEL) or not token or len(token) > 32:
        await _safe_answer_callback(callback_query, "⚠️ داواکاری نادروستە.")
        return {"status": "rejected", "reason": "invalid_callback_data"}

    state_key = f"{PENDING_POST_KEY_PREFIX}{token}"
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    target_db, owns_db = await _open_control_db(db)
    try:
        record = await target_db.get_bot_state(state_key, default=None)
        if not isinstance(record, dict):
            await _safe_answer_callback(callback_query, "⚠️ ئەم پۆستە نەدۆزرایەوە یان بەسەرچووە.")
            return {"status": "rejected", "reason": "not_found"}

        if int(record.get("admin_user_id", -1)) != int(sender_id):
            await _safe_answer_callback(callback_query, "⛔ ڕێگەت پێنەدراوە.", show_alert=True)
            await record_admin_audit(
                target_db,
                action="callback_owner_mismatch",
                actor_id=sender_id,
                details=f"token={token}",
                level="WARNING",
            )
            return {"status": "ignored", "reason": "owner_mismatch"}

        current_status = str(record.get("status") or "").upper()
        if current_status != "PENDING":
            if current_status == "PUBLISHED":
                await _safe_answer_callback(callback_query, "✅ ئەم پۆستە پێشتر بڵاوکراوەتەوە.")
            elif current_status == "CANCELLED":
                await _safe_answer_callback(callback_query, "❌ ئەم پۆستە پێشتر هەڵوەشێنراوەتەوە.")
            else:
                await _safe_answer_callback(callback_query, "ℹ️ ئەم داواکارییە پێشتر جێبەجێ کراوە.")
            return {"status": "already_handled", "prior_status": current_status, "pending_id": token}

        exp_dt = parse_utc_timestamp(record.get("expires_at"))
        if exp_dt is not None and ref_now > exp_dt:
            record["status"] = "EXPIRED"
            await target_db.set_bot_state(state_key, record)
            await _safe_answer_callback(callback_query, "⌛ کاتی ئەم پێشبینینە بەسەرچووە.", show_alert=True)
            await _safe_edit_callback_message(
                bot, callback_query, "⌛ کاتی ئەم پۆستە بەسەرچوو. تکایە دووبارە بینێرە."
            )
            return {"status": "expired", "pending_id": token}

        if action == CB_CANCEL:
            record["status"] = "CANCELLED"
            record["handled_at"] = ref_now.isoformat()
            await target_db.set_bot_state(state_key, record)
            await record_admin_audit(
                target_db,
                action="pending_post_cancelled",
                actor_id=sender_id,
                details=f"token={token}",
            )
            await _safe_answer_callback(callback_query, "❌ هەڵوەشێنرایەوە.")
            await _safe_edit_callback_message(bot, callback_query, "❌ بڵاوکردنەوە هەڵوەشێنرایەوە.")
            return {"status": "cancelled", "pending_id": token}

        # Mark PUBLISHING before sending to prevent duplicate publish on rapid double-clicks
        record["status"] = "PUBLISHING"
        await target_db.set_bot_state(state_key, record)

        force_breaking = action == CB_PUBLISH_BREAKING
        cb_msg = getattr(callback_query, "message", None)
        # Build lightweight authorized synthetic message for publish_admin_manual_post
        from types import SimpleNamespace

        synth_msg = SimpleNamespace(
            from_user=getattr(callback_query, "from_user", None),
            chat=getattr(cb_msg, "chat", None)
            or SimpleNamespace(id=record.get("chat_id"), type="private"),
            message_id=record.get("source_message_id") or getattr(cb_msg, "message_id", None),
            text=record.get("raw_text", ""),
            caption=None,
            photo=None,
            video=None,
            animation=None,
            document=None,
        )

        pub_result = await publish_admin_manual_post(
            bot,
            synth_msg,  # type: ignore[arg-type]
            card_generator=card_generator,
            formatter=formatter,
            channel_id=channel_id,
            admin_chat_id=admin_chat_id,
            video_file_id=record.get("video_file_id"),
            photo_file_id=record.get("photo_file_id"),
            caption_override=record.get("raw_text", ""),
            force_breaking=force_breaking,
            reply_confirm=False,
            db=target_db,
        )

        if pub_result.get("status") == "published":
            record["status"] = "PUBLISHED"
            record["published_message_id"] = pub_result.get("message_id")
            record["is_breaking"] = bool(force_breaking)
            record["handled_at"] = ref_now.isoformat()
            await target_db.set_bot_state(state_key, record)
            await record_admin_audit(
                target_db,
                action="pending_post_published",
                actor_id=sender_id,
                details=f"token={token} msg_id={pub_result.get('message_id')} breaking={force_breaking}",
            )
            mode_label = "🔴 بەپەلە" if force_breaking else "📰 ئاسایی"
            link = pub_result.get("channel_link") or ""
            confirm_text = f"✅ بڵاوکرایەوە ({mode_label})\n🆔 {pub_result.get('message_id')}"
            if link:
                confirm_text = f"{confirm_text}\n🔗 {link}"
            await _safe_answer_callback(callback_query, "✅ بڵاوکرایەوە")
            await _safe_edit_callback_message(bot, callback_query, confirm_text)
            return {**pub_result, "pending_id": token}

        # Roll back to PENDING on transient publish error so admin can retry cleanly
        record["status"] = "PENDING"
        await target_db.set_bot_state(state_key, record)
        await _safe_answer_callback(callback_query, "❌ هەڵە لە بڵاوکردنەوەدا ڕوویدا.", show_alert=True)
        return {**pub_result, "pending_id": token}
    finally:
        await _close_control_db(target_db, owns_db)


async def handle_admin_update(
    bot: Bot,
    update: Optional[Update],
    *,
    db: Any = None,
    card_generator: Any = None,
    formatter: Any = None,
    channel_id: Any = None,
    admin_chat_id: Any = None,
    confirm_before_publish: Optional[bool] = None,
) -> dict[str, Any]:
    """
    Unified entrypoint for Telegram webhook & polling updates:
      1. Routes inline `callback_query` to `handle_admin_callback_query`
      2. Routes slash commands (`/status`, `/pause`, `/resume`, `/glossary`) to `handle_admin_command`
      3. Routes manual admin posts either to interactive confirmation preview
         (`confirm_before_publish=True`) or direct immediate publishing.
    """
    if update is None:
        return {"status": "ignored"}

    callback_query = getattr(update, "callback_query", None)
    if callback_query is not None:
        return await handle_admin_callback_query(
            bot,
            callback_query,
            db=db,
            card_generator=card_generator,
            formatter=formatter,
            channel_id=channel_id,
            admin_chat_id=admin_chat_id,
        )

    message = getattr(update, "effective_message", None) or getattr(update, "message", None)
    if message is None:
        return {"status": "ignored"}

    msg_text = (getattr(message, "text", None) or "").strip()
    if msg_text.startswith("/"):
        return await handle_admin_command(
            bot,
            message,
            db=db,
            admin_chat_id=admin_chat_id,
        )

    use_confirm = (
        bool(getattr(config, "ADMIN_CONFIRM_BEFORE_PUBLISH", False))
        if confirm_before_publish is None
        else bool(confirm_before_publish)
    )
    if use_confirm:
        return await create_pending_admin_post(
            bot,
            message,
            db=db,
            admin_chat_id=admin_chat_id,
        )

    video_file_id = extract_admin_video_file_id(message)
    video_caption = getattr(message, "caption", None) if video_file_id else None
    return await publish_admin_manual_post(
        bot,
        message,
        card_generator=card_generator,
        formatter=formatter,
        channel_id=channel_id,
        admin_chat_id=admin_chat_id,
        video_file_id=video_file_id,
        caption_override=video_caption,
        db=db,
    )
