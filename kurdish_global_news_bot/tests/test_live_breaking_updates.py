"""
Comprehensive unit tests for Breaking News Tiering (`🔴 بەپەلە`) and Live Post Updating:
  1. SQLite Migration 11 (`published_events` schema) & Database CRUD round-trip
  2. Multi-source breaking promotion within BREAKING_WINDOW_MINUTES + Tier-1 high-urgency trigger
  3. Live in-place editing: `edit_message_caption` (has_media=True) vs `edit_message_text` (has_media=False)
  4. Timestamped Sorani update block (`🔄 نوێکرایەوە (HH:MM): ...`) & `🔴 بەپەلە` header promotion
  5. 1024-char caption overflow fallback to threaded reply (`reply_to_message_id`)
  6. `MAX_UPDATES_PER_POST` cap & `LIVE_UPDATE_WINDOW_HOURS` expiration
  7. Graceful handling of `MessageNotModified` and deleted/uneditable messages
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import pytest
from telegram.error import BadRequest

from processing.live_event_updater import (
    BREAKING_HEADER_BADGE,
    LivePostUpdater,
    build_live_update_block,
    compose_updated_message,
    extract_source_domain,
    promote_text_to_breaking,
)
from storage.database import Database
from storage.migrations import run_migrations
from storage.models import Article, PublishedEvent
from tg_bot.publisher import TelegramPublisher


def _make_article(
    *,
    title: str,
    url: str,
    source_name: str,
    translated_title: str,
    translated_summary: str,
    fingerprint: str = "fp_kirkuk_drone_01",
    score: float = 8.2,
    is_breaking: bool = False,
) -> Article:
    return Article(
        original_url=url,
        canonical_url=Article.canonicalize_url(url),
        original_title=title,
        normalized_title=Article.normalize_title(title),
        translated_title=translated_title,
        translated_summary=translated_summary,
        source_name=source_name,
        category="military_conflict",
        importance_score=score,
        is_breaking=is_breaking,
        event_fingerprint=fingerprint,
    )


def _make_publisher() -> tuple[TelegramPublisher, AsyncMock]:
    mock_bot = AsyncMock()
    mock_bot.edit_message_caption = AsyncMock(return_value=MagicMock(message_id=5001))
    mock_bot.edit_message_text = AsyncMock(return_value=MagicMock(message_id=5002))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=9001))

    pub = TelegramPublisher()
    pub._bot = mock_bot
    pub._channel_id = "@KurdishGlobalNews"
    return pub, mock_bot


# ═══════════════════════════════════════════════════════════════════
# 1. Schema Migration & SQLite PublishedEvent CRUD
# ═══════════════════════════════════════════════════════════════════


class TestPublishedEventsMigrationAndStorage:
    @pytest.mark.asyncio
    async def test_migration_11_creates_published_events_on_legacy_db(self, tmp_path):
        db_file = tmp_path / "legacy_v10.db"
        async with aiosqlite.connect(str(db_file)) as conn:
            await conn.execute("CREATE TABLE articles (id INTEGER PRIMARY KEY)")
            await conn.execute("PRAGMA user_version = 10")
            await conn.commit()

            await run_migrations(conn)

            async with conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='published_events'"
            ) as cur:
                row = await cur.fetchone()
            assert row is not None and row[0] == "published_events"

    @pytest.mark.asyncio
    async def test_published_events_crud_roundtrip(self, tmp_path):
        db = Database(str(tmp_path / "live_events.db"))
        await db.connect()
        try:
            now_iso = datetime.now(timezone.utc).isoformat()
            pe = PublishedEvent(
                event_fingerprint="fp_event_abc",
                telegram_chat_id="@KurdishGlobalNews",
                telegram_message_id=4200,
                has_media=True,
                is_breaking=False,
                source_domains=["reuters.com", "reuters.com"],  # deduplicated
                update_count=0,
                rendered_text="⚔️ <b>سەردێڕی تاقیکردنەوە</b>",
                published_at=now_iso,
                last_updated_at=now_iso,
            )
            await db.upsert_published_event(pe)

            loaded = await db.get_published_event("fp_event_abc")
            assert loaded is not None
            assert loaded.telegram_message_id == 4200
            assert loaded.has_media is True
            assert loaded.is_breaking is False
            assert loaded.source_domains == ["reuters.com"]
            assert loaded.update_count == 0

            # Upsert update
            loaded.is_breaking = True
            loaded.source_domains.append("aljazeera.com")
            loaded.update_count = 1
            await db.upsert_published_event(loaded)

            reloaded = await db.get_published_event("fp_event_abc")
            assert reloaded is not None
            assert reloaded.is_breaking is True
            assert reloaded.source_domains == ["reuters.com", "aljazeera.com"]
            assert reloaded.update_count == 1

            recent = await db.get_recent_published_events(hours=2.0)
            assert len(recent) == 1
        finally:
            await db.close()


# ═══════════════════════════════════════════════════════════════════
# 2. Breaking News Tiering (`🔴 بەپەلە`)
# ═══════════════════════════════════════════════════════════════════


class TestBreakingNewsTiering:
    def test_multi_source_corroboration_within_window_triggers_breaking(self):
        updater = LivePostUpdater(breaking_min_sources=2, breaking_window_minutes=15)
        t0 = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)

        art_reuters = _make_article(
            title="Missile intercepted over Erbil",
            url="https://www.reuters.com/world/erbil-missile-1",
            source_name="Reuters",
            translated_title="مووشەکێک لە ئاسمانی هەولێر تێکشکێندرا",
            translated_summary="بەرگریی ئاسمانی مووشەکێکی لە نزیک هەولێر تێکشکاند.",
            score=8.0,
        )
        # 1st trusted source -> NOT breaking yet (score < 9.0)
        ev1 = updater.evaluate_breaking_status(art_reuters, now=t0)
        assert ev1.is_breaking is False
        assert ev1.independent_sources == ("reuters.com",)

        # Same source domain again -> still 1 independent source -> NOT breaking
        art_reuters_2 = _make_article(
            title="Missile intercepted over Erbil update",
            url="https://reuters.com/world/erbil-missile-2",
            source_name="Reuters",
            translated_title="مووشەکێک لە ئاسمانی هەولێر تێکشکێندرا",
            translated_summary="بەرگریی ئاسمانی مووشەکێکی لە نزیک هەولێر تێکشکاند.",
            score=8.0,
        )
        ev_same = updater.evaluate_breaking_status(art_reuters_2, now=t0 + timedelta(minutes=3))
        assert ev_same.is_breaking is False

        # 2nd independent trusted source within 15m -> BREAKING!
        art_aj = _make_article(
            title="Air defense downs missile near Erbil",
            url="https://www.aljazeera.com/news/2026/erbil-missile",
            source_name="Al Jazeera",
            translated_title="بەرگریی ئاسمانی مووشەکێکی لە نزیک هەولێر خستە خوارەوە",
            translated_summary="سەرچاوەکان تێکشکاندنی مووشەکەکەیان پشتڕاست کردەوە.",
            score=8.1,
        )
        ev2 = updater.evaluate_breaking_status(art_aj, now=t0 + timedelta(minutes=8))
        assert ev2.is_breaking is True
        assert "multi_source_corroboration" in ev2.reason
        assert set(ev2.independent_sources) == {"reuters.com", "aljazeera.com"}

    def test_tier1_high_urgency_triggers_breaking_immediately(self):
        updater = LivePostUpdater(breaking_min_sources=2, breaking_tier1_min_score=9.0)
        art = _make_article(
            title="Major airstrikes hit capital airbase",
            url="https://reuters.com/world/major-strike",
            source_name="Reuters",
            translated_title="هێرشی ئاسمانی کرایە سەر بنکەیەکی سەربازی",
            translated_summary="زانیارییە سەرەتاییەکان باس لە زیانی گەورە دەکەن.",
            fingerprint="fp_tier1_urgent",
            score=9.4,
        )
        ev = updater.evaluate_breaking_status(art)
        assert ev.is_breaking is True
        assert "tier1_high_urgency" in ev.reason

    def test_promote_text_to_breaking_is_idempotent(self):
        base = "⚔️ <b>هێرشی درۆنی کرایە سەر کەرکووک</b>\n\nپوختەی هەواڵ."
        promoted = promote_text_to_breaking(base)
        assert f"<b>{BREAKING_HEADER_BADGE} | " in promoted
        assert promote_text_to_breaking(promoted) == promoted


# ═══════════════════════════════════════════════════════════════════
# 3. Live In-Place Editing, Overflow Reply, Caps & Edge Cases
# ═══════════════════════════════════════════════════════════════════


class TestLivePostUpdater:
    @pytest.mark.asyncio
    async def test_media_post_edits_caption_in_place_and_promotes_to_breaking(self, tmp_path):
        db = Database(str(tmp_path / "media_edit.db"))
        await db.connect()
        pub, mock_bot = _make_publisher()
        updater = LivePostUpdater(
            breaking_min_sources=2,
            breaking_window_minutes=15,
            live_update_window_hours=2.0,
            max_updates_per_post=4,
            timezone_name="Asia/Baghdad",
        )
        t0 = datetime(2026, 12, 5, 11, 0, tzinfo=timezone.utc)  # 14:00 Baghdad
        try:
            initial_caption = (
                "⚔️ <b>هێرشی درۆنی کرایە سەر بنکەیەکی سەربازی لە کەرکووک</b>\n\n"
                "سەرچاوە ئەمنییەکان ڕایانگەیاند دوو درۆن ئاراستەی بنکەکە کراون.\n"
                "━━━━━━━━━━━━━━━\n📂 شەڕ و سەربازی\n📡 Reuters"
            )
            await db.upsert_published_event(
                PublishedEvent(
                    event_fingerprint="fp_kirkuk_drone_01",
                    telegram_chat_id="@KurdishGlobalNews",
                    telegram_message_id=5001,
                    has_media=True,
                    is_breaking=False,
                    source_domains=["reuters.com"],
                    update_count=0,
                    rendered_text=initial_caption,
                    published_at=t0.isoformat(),
                    last_updated_at=t0.isoformat(),
                )
            )

            follow_up = _make_article(
                title="Al Jazeera confirms 3 wounded in Kirkuk drone strike",
                url="https://www.aljazeera.com/news/kirkuk-3-wounded",
                source_name="Al Jazeera",
                translated_title="سێ سەرباز لە هێرشە درۆنییەکەی کەرکووک بریندار بوون",
                translated_summary="بەپێی زانیارییە نوێیەکان ٣ سەرباز بریندار بوون و ئاگرەکە کۆنتڕۆڵ کرا.",
                fingerprint="fp_kirkuk_drone_01",
                score=8.3,
            )

            res = await updater.try_apply_live_update(
                follow_up, db, pub, now=t0 + timedelta(minutes=7)
            )
            assert res.handled is True
            assert res.action == "edited_in_place"
            assert res.promoted_to_breaking is True
            mock_bot.edit_message_caption.assert_awaited_once()
            mock_bot.edit_message_text.assert_not_called()

            sent_caption = mock_bot.edit_message_caption.call_args.kwargs["caption"]
            assert BREAKING_HEADER_BADGE in sent_caption
            assert "🔄 <b>نوێکرایەوە (14:07):</b>" in sent_caption
            assert "٣ سەرباز بریندار بوون" in sent_caption
            assert len(sent_caption) <= 1024

            updated_db = await db.get_published_event("fp_kirkuk_drone_01")
            assert updated_db is not None
            assert updated_db.is_breaking is True
            assert updated_db.update_count == 1
            assert set(updated_db.source_domains) == {"reuters.com", "aljazeera.com"}
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_text_only_post_uses_edit_message_text(self, tmp_path):
        db = Database(str(tmp_path / "text_edit.db"))
        await db.connect()
        pub, mock_bot = _make_publisher()
        updater = LivePostUpdater(timezone_name="Asia/Baghdad")
        t0 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
        try:
            await db.upsert_published_event(
                PublishedEvent(
                    event_fingerprint="fp_text_only",
                    telegram_chat_id="@KurdishGlobalNews",
                    telegram_message_id=5002,
                    has_media=False,
                    is_breaking=False,
                    source_domains=["rudaw.net"],
                    update_count=0,
                    rendered_text="🌍 <b>کۆبوونەوەی ئەنجوومەنی وەزیران دەستیپێکرد</b>\n\nگفتوگۆ لەسەر بودجە دەکرێت.",
                    published_at=t0.isoformat(),
                    last_updated_at=t0.isoformat(),
                )
            )
            upd_art = _make_article(
                title="Cabinet approves new provincial budget allocation",
                url="https://kurdistan24.net/ckb/story/budget-approved",
                source_name="Kurdistan24",
                translated_title="ئەنجوومەنی وەزیران پشکی پارێزگاکانی پەسەند کرد",
                translated_summary="لە کۆتایی دانیشتنەکەدا بڕیاری خەرجکردنی بودجەی پارێزگاکان دەرچوو.",
                fingerprint="fp_text_only",
            )
            res = await updater.try_apply_live_update(
                upd_art, db, pub, now=t0 + timedelta(minutes=25)
            )
            assert res.handled is True
            assert res.action == "edited_in_place"
            mock_bot.edit_message_text.assert_awaited_once()
            mock_bot.edit_message_caption.assert_not_called()
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_caption_overflow_beyond_1024_falls_back_to_threaded_reply(self, tmp_path):
        db = Database(str(tmp_path / "overflow.db"))
        await db.connect()
        pub, mock_bot = _make_publisher()
        updater = LivePostUpdater(timezone_name="Asia/Baghdad")
        t0 = datetime(2026, 12, 5, 13, 0, tzinfo=timezone.utc)
        try:
            # 960-char existing caption -> appending a 120-char update exceeds 1024
            long_caption = "⚔️ <b>سەردێڕی گرنگ</b>\n\n" + ("زانیاریی ورد لەسەر ڕووداوەکە. " * 32)
            assert 920 <= len(long_caption) <= 1020
            await db.upsert_published_event(
                PublishedEvent(
                    event_fingerprint="fp_overflow",
                    telegram_chat_id="@KurdishGlobalNews",
                    telegram_message_id=5003,
                    has_media=True,
                    is_breaking=True,
                    source_domains=["reuters.com"],
                    update_count=1,
                    rendered_text=long_caption,
                    published_at=t0.isoformat(),
                    last_updated_at=t0.isoformat(),
                )
            )

            upd_art = _make_article(
                title="Official statement confirms ceasefire talks",
                url="https://aljazeera.com/news/ceasefire-overflow",
                source_name="Al Jazeera",
                translated_title="بەیاننامەی فەرمی دانوستانی ئاگربەستی پشتڕاست کردەوە",
                translated_summary=(
                    "وەزارەتی دەرەوە لە ڕاگەیێندراوێکی فەرمیدا پشتڕاستی کردەوە کە شاندەکان لەسەر "
                    "ئاگربەستی کاتی و کردنەوەی ڕێڕەوی مرۆیی ڕێککەوتوون."
                ),
                fingerprint="fp_overflow",
            )
            res = await updater.try_apply_live_update(
                upd_art, db, pub, now=t0 + timedelta(minutes=10)
            )
            assert res.handled is True
            assert res.action == "overflow_reply"
            assert res.message_id == 9001
            mock_bot.edit_message_caption.assert_not_called()
            mock_bot.send_message.assert_awaited_once()
            send_kwargs = mock_bot.send_message.call_args.kwargs
            assert send_kwargs["reply_to_message_id"] == 5003
            assert "🔄 <b>نوێکرایەوە" in send_kwargs["text"]

            updated_db = await db.get_published_event("fp_overflow")
            assert updated_db is not None and updated_db.update_count == 2
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_max_updates_per_post_cap_enforced(self, tmp_path):
        db = Database(str(tmp_path / "cap.db"))
        await db.connect()
        pub, mock_bot = _make_publisher()
        updater = LivePostUpdater(max_updates_per_post=4)
        t0 = datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc)
        try:
            await db.upsert_published_event(
                PublishedEvent(
                    event_fingerprint="fp_capped",
                    telegram_chat_id="@KurdishGlobalNews",
                    telegram_message_id=5004,
                    has_media=True,
                    is_breaking=True,
                    source_domains=["reuters.com", "aljazeera.com"],
                    update_count=4,  # Already at MAX_UPDATES_PER_POST
                    rendered_text="⚔️ <b>هەواڵی بەردەوام</b>",
                    published_at=t0.isoformat(),
                    last_updated_at=t0.isoformat(),
                )
            )
            art = _make_article(
                title="5th update should be skipped",
                url="https://rudaw.net/5th-update",
                source_name="Rudaw",
                translated_title="نوێکردنەوەی پێنجەم",
                translated_summary="زانیاریی نوێ کە نابێت دەستکاری پۆستەکە بکات.",
                fingerprint="fp_capped",
            )
            res = await updater.try_apply_live_update(art, db, pub, now=t0 + timedelta(minutes=15))
            assert res.handled is False
            assert res.reason == "max_updates_per_post_reached"
            mock_bot.edit_message_caption.assert_not_called()
            mock_bot.send_message.assert_not_called()
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_message_not_modified_and_deleted_message_handled_gracefully(self, tmp_path):
        db = Database(str(tmp_path / "edge_errors.db"))
        await db.connect()
        pub, mock_bot = _make_publisher()
        updater = LivePostUpdater()
        t0 = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)
        try:
            await db.upsert_published_event(
                PublishedEvent(
                    event_fingerprint="fp_err",
                    telegram_chat_id="@KurdishGlobalNews",
                    telegram_message_id=5005,
                    has_media=True,
                    is_breaking=False,
                    source_domains=["reuters.com"],
                    update_count=0,
                    rendered_text="⚔️ <b>هەواڵی یەکەم</b>",
                    published_at=t0.isoformat(),
                    last_updated_at=t0.isoformat(),
                )
            )
            art = _make_article(
                title="Corroborating report from Al Jazeera",
                url="https://aljazeera.com/news/corrob-1",
                source_name="Al Jazeera",
                translated_title="پشتڕاستکردنەوەی هەواڵەکە",
                translated_summary="بەرپرسان وردەکاریی نوێیان بڵاوکردەوە.",
                fingerprint="fp_err",
            )

            # Case 1: MessageNotModified -> handled cleanly, no crash
            mock_bot.edit_message_caption.side_effect = BadRequest("Message is not modified")
            res1 = await updater.try_apply_live_update(art, db, pub, now=t0 + timedelta(minutes=5))
            assert res1.handled is True
            assert res1.action == "not_modified"

            # Case 2: Deleted/uneditable message -> returns error cleanly without raising
            mock_bot.edit_message_caption.side_effect = BadRequest("Bad Request: message to edit not found")
            res2 = await updater.try_apply_live_update(art, db, pub, now=t0 + timedelta(minutes=6))
            assert res2.handled is False
            assert res2.action == "error"
            assert res2.reason == "message_uneditable_or_deleted"
        finally:
            await db.close()
