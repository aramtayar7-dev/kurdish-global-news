"""
Mocked, zero-network unit tests for the 5 production newsroom upgrades:
  1. Sorani Editorial Linter & Number Guard (`processing/sorani_linter.py`)
     + Sorani dedup stopword/threshold guard.
  2. Live Post Edit for Breaking Updates (30m window, max 3 edits, 1024/4096 limits).
  3. Rumor Shield (single-source OSINT prefix -> 2nd-source confirmation upgrade via Live Edit).
  4. Auto-Pinned Live Crisis Tracker (stored in `bot_state` JSON: buffer -> silent pin -> edit -> 12h auto-unpin).
  5. Weekly Telethon Analytics Report (`--weekly-report` CLI, DB source join, Sorani formatting, graceful fallbacks).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import config
import main as bot_main
from core.crisis_tracker import (
    CRISIS_TRACKER_STATE_KEY,
    CrisisTracker,
    format_crisis_tracker_message,
    resolve_crisis_cluster,
)
from core.source_verifier import (
    RUMOR_SHIELD_PREFIX,
    apply_rumor_shield_prefix,
    format_confirmed_sources_badge,
    needs_rumor_shield,
    upgrade_rumor_shield_to_confirmed,
)
from monitoring.weekly_report import (
    ChannelPostStat,
    build_weekly_analytics,
    fetch_weekly_channel_posts,
    format_weekly_report_sorani,
    join_posts_with_db_sources,
    send_weekly_report,
)
from processing.deduplicator import (
    OUTCOME_NEW_STORY,
    SemanticDeduplicator,
    _SORANI_STOPWORDS,
    _is_generic_conflict_token,
    normalize_arabic_kurdish_text,
)
from processing.live_event_updater import (
    MEDIA_CAPTION_LIMIT,
    TEXT_MESSAGE_LIMIT,
    LivePostUpdater,
    compose_updated_message,
)
from processing.sorani_linter import (
    lint_sorani_article,
    lint_sorani_text,
    run_number_guard,
)
from storage.database import Database
from storage.models import Article, PublishedEvent
from tg_bot.publisher import TelegramPublisher


def _make_article(
    *,
    title: str,
    url: str,
    source_name: str = "Clash Report",
    summary: str = "",
    translated_title: str = "",
    translated_summary: str = "",
    is_breaking: bool = True,
    score: float = 9.0,
    fingerprint: str = "fp_test_upgrade_01",
    published_at: str | None = None,
) -> Article:
    art = Article(
        original_url=url,
        canonical_url=Article.canonicalize_url(url),
        original_title=title,
        normalized_title=Article.normalize_title(title),
        original_summary=summary or title,
        translated_title=translated_title,
        translated_summary=translated_summary,
        source_name=source_name,
        category="military_conflict",
        is_breaking=is_breaking,
        importance_score=score,
        published_at=published_at or datetime.now(timezone.utc).isoformat(),
        event_fingerprint=fingerprint,
    )
    return art


def _make_publisher() -> tuple[TelegramPublisher, MagicMock]:
    pub = TelegramPublisher()
    pub._channel_id = "@KurdishGlobalNews"
    bot = MagicMock()
    bot.edit_message_caption = AsyncMock(return_value=True)
    bot.edit_message_text = AsyncMock(return_value=True)
    bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=7700))
    bot.pin_chat_message = AsyncMock(return_value=True)
    bot.unpin_chat_message = AsyncMock(return_value=True)
    pub._bot = bot
    return pub, bot


# ═══════════════════════════════════════════════════════════════════════════
# 1. Sorani Editorial Linter & Number Guard + Dedup Stopword Guard
# ═══════════════════════════════════════════════════════════════════════════
class TestSoraniLinterAndNumberGuard:
    def test_normalizes_stray_arabic_chars_and_fixes_literal_ai_slips(self):
        raw = (
            "تەقينەوه لە سەرۆکشارەى ئۆکرانيه ١٠ کوشتار لێکەوتەوە و حكومەته ڕایگەیاند "
            "https://example.com/key?a=ي"
        )
        cleaned, fixes = lint_sorani_text(raw)

        assert "ي" not in cleaned.split("https://")[0]
        assert "ك" not in cleaned.split("https://")[0]
        assert "ئۆکرانیە" in cleaned
        assert "تەقینەوە" in cleaned
        assert "حکومەتە" in cleaned
        assert "پایتەختی" in cleaned
        assert "سەرۆکشارەی" not in cleaned
        assert "کوژراوی لێکەوتەوە" in cleaned
        assert "کوشتار لێکەوتەوە" not in cleaned
        # URLs are preserved verbatim
        assert "https://example.com/key?a=ي" in cleaned
        assert "arabic_ya_to_sorani_ya" in fixes
        assert "trailing_arabic_ha_to_sorani_ae" in fixes
        assert "kushtar_lekawtawa_to_kuzhrawi" in fixes

    def test_number_guard_warns_and_autocorrects_unambiguous_mismatch(self, caplog):
        with caplog.at_level(logging.WARNING):
            res = run_number_guard(
                "Airstrike leaves 14 killed and inflation hits 23% with $500 million aid.",
                "لە هێرشە ئاسمانییەکەدا ١٨ کوژراو و هەڵاوسان گەیشتە 23% بە هاوکاری 500 ملیۆن دۆلار.",
                context_label="airstrike",
            )
        # Unambiguous single casualty mismatch corrected in Kurdish digit script
        assert "١٤ کوژراو" in res.text
        assert "١٨ کوژراو" not in res.text
        assert any("casualty:18->14" in c for c in res.corrections)
        assert "[NUMBER GUARD]" in caplog.text

    def test_number_guard_logs_missing_major_figures_without_mangling(self, caplog):
        with caplog.at_level(logging.WARNING):
            res = lint_sorani_article(
                translated_title="وەزارەتی بەرگریی ڕووسیا درۆنەکانی ئۆکرانیای خستە خوارەوە",
                translated_summary="لە شەوی ڕابردوودا ژمارەیەک درۆن خرانە خوارەوە.",
                source_title="Russian MoD downed 164 Ukrainian drones overnight",
                source_summary="Defense systems intercepted 164 drones across multiple regions.",
            )
        assert any("164" in w for w in res.number_warnings)
        assert "[NUMBER GUARD]" in caplog.text

    @pytest.mark.asyncio
    async def test_dedup_stopwords_and_threshold_guard(self, tmp_path):
        for w in ("زیاتر", "کەمتر", "ئەمڕۆ", "ئێستا", "ڕایگەیاند", "هێرش", "درۆن", "مووشەک"):
            norm = normalize_arabic_kurdish_text(w)
            assert norm in _SORANI_STOPWORDS
            assert _is_generic_conflict_token(norm) is True

        db = Database(str(tmp_path / "dedup_guard.db"))
        await db.connect()
        try:
            dedup = SemanticDeduplicator(db)
            old_ts = (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat()
            hist = [
                {
                    "id": 1,
                    "source_name": "TASS",
                    "original_title": "Russian MoD: 164 Ukrainian drones downed",
                    "translated_title": "وەزارەتی بەرگریی ڕووسیا: ١٦٤ درۆنی ئۆکرانیا خرانە خوارەوە",
                    "translated_summary": "وەزارەتی بەرگریی ڕووسیا ڕایگەیاند زیاتر لە ١٦٤ درۆن خرانە خوارەوە.",
                    "published_at": old_ts,
                    "discovered_at": old_ts,
                }
            ]
            cand = _make_article(
                title="UAV's are attacking Kiev",
                url="https://t.me/clashreport/1",
                translated_title="هێرشی درۆنی بۆ سەر کیێڤ",
                translated_summary="زانیاری زیاتر لەسەر هێرشە درۆنییەکان بڵاونەکراوەتەوە.",
            )
            res = await dedup.check_post_translation_duplicate(cand, recent_history=hist)
            assert res.is_duplicate is False
            assert res.classification == OUTCOME_NEW_STORY
        finally:
            await db.close()


# ═══════════════════════════════════════════════════════════════════════════
# 2. Live Post Edit for Breaking Updates (30m window, max 3 edits, char caps)
# ═══════════════════════════════════════════════════════════════════════════
class TestLivePostEditBreakingGuards:
    def test_compose_updated_message_enforces_1024_and_4096_limits(self):
        long_caption = "A" * 980
        upd = "\n\n🔄 <b>نوێکرایەوە (12:00):</b> " + ("ب" * 100)
        new_cap, overflow_cap = compose_updated_message(long_caption, upd, has_media=True)
        assert new_cap is None and overflow_cap is True

        short_cap = "هەواڵی سەرەکی"
        new_ok, overflow_ok = compose_updated_message(short_cap, upd, has_media=True)
        assert overflow_ok is False and new_ok is not None and len(new_ok) <= MEDIA_CAPTION_LIMIT

        long_text = "T" * 4050
        new_txt, overflow_txt = compose_updated_message(long_text, upd, has_media=False)
        assert new_txt is None and overflow_txt is True

        short_text = "دەقی درێژی هەواڵ"
        new_tok, overflow_tok = compose_updated_message(short_text, upd, has_media=False)
        assert overflow_tok is False and new_tok is not None and len(new_tok) <= TEXT_MESSAGE_LIMIT

    @pytest.mark.asyncio
    async def test_breaking_post_respects_30m_window_and_default_max_3_edits(self, tmp_path):
        assert config.MAX_UPDATES_PER_POST == 3
        assert config.LIVE_UPDATE_BREAKING_WINDOW_MINUTES == 30

        db = Database(str(tmp_path / "live_edit_brk.db"))
        await db.connect()
        pub, mock_bot = _make_publisher()
        updater = LivePostUpdater()
        t0 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
        try:
            await db.upsert_published_event(
                PublishedEvent(
                    event_fingerprint="fp_brk_30m",
                    telegram_chat_id="@KurdishGlobalNews",
                    telegram_message_id=6001,
                    has_media=True,
                    is_breaking=True,
                    source_domains=["reuters.com"],
                    update_count=0,
                    rendered_text="🔴 <b>بەپەلە | هێرش لە بەغدا</b>\n\nوردەکاری سەرەتایی.",
                    published_at=t0.isoformat(),
                    last_updated_at=t0.isoformat(),
                )
            )
            art = _make_article(
                title="2nd source reports 5 wounded in Baghdad blast",
                url="https://apnews.com/baghdad-5",
                source_name="AP News",
                translated_summary="لە ئەنجامی تەقینەوەکەدا ٥ کەس بریندار بوون.",
                fingerprint="fp_brk_30m",
            )
            # Within 30m -> edited in place
            res_ok = await updater.try_apply_live_update(art, db, pub, now=t0 + timedelta(minutes=20))
            assert res_ok.handled is True and res_ok.action == "edited_in_place"
            mock_bot.edit_message_caption.assert_awaited_once()
            assert "🔄 <b>نوێکرایەوە" in mock_bot.edit_message_caption.call_args.kwargs["caption"]

            # After 30m -> skipped (outside_breaking_edit_window)
            res_late = await updater.try_apply_live_update(art, db, pub, now=t0 + timedelta(minutes=35))
            assert res_late.handled is False and res_late.reason == "outside_breaking_edit_window"

            # Already at 3 edits -> skipped (max_updates_per_post_reached)
            await db.upsert_published_event(
                PublishedEvent(
                    event_fingerprint="fp_brk_cap3",
                    telegram_chat_id="@KurdishGlobalNews",
                    telegram_message_id=6002,
                    has_media=False,
                    is_breaking=True,
                    source_domains=["reuters.com", "apnews.com"],
                    update_count=3,
                    rendered_text="🔴 <b>بەپەلە | هەواڵ</b>",
                    published_at=t0.isoformat(),
                    last_updated_at=t0.isoformat(),
                )
            )
            art_cap = _make_article(
                title="4th source update",
                url="https://bbc.com/4th",
                source_name="BBC",
                translated_summary="نوێکردنەوەی چوارەم.",
                fingerprint="fp_brk_cap3",
            )
            res_cap = await updater.try_apply_live_update(art_cap, db, pub, now=t0 + timedelta(minutes=10))
            assert res_cap.handled is False and res_cap.reason == "max_updates_per_post_reached"
        finally:
            await db.close()


# ═══════════════════════════════════════════════════════════════════════════
# 3. Rumor Shield (Single-Source OSINT -> 2nd-Source Confirmation Upgrade)
# ═══════════════════════════════════════════════════════════════════════════
class TestRumorShield:
    def test_single_source_osint_gets_rumor_prefix_tier1_does_not(self):
        osint_art = _make_article(
            title="Explosion reported near Erbil military site",
            url="https://t.me/osintdefender/1234",
            source_name="OSINTdefender",
            translated_summary="دەنگی تەقینەوەیەک لە نزیک هەولێر بیسترا.",
            is_breaking=True,
        )
        assert needs_rumor_shield(osint_art, corroboration_count=1) is True
        assert needs_rumor_shield(osint_art, corroboration_count=2) is False

        tier1_art = _make_article(
            title="Explosion reported near Erbil military site",
            url="https://reuters.com/world/erbil-1",
            source_name="Reuters",
            translated_summary="دەنگی تەقینەوەیەک لە نزیک هەولێر بیسترا.",
            is_breaking=True,
        )
        assert needs_rumor_shield(tier1_art, corroboration_count=1) is False

        prefixed = apply_rumor_shield_prefix("دەنگی تەقینەوەیەک لە نزیک هەولێر بیسترا.")
        assert prefixed.startswith(RUMOR_SHIELD_PREFIX)
        # Idempotent
        assert apply_rumor_shield_prefix(prefixed).count(RUMOR_SHIELD_PREFIX) == 1

    @pytest.mark.asyncio
    async def test_second_source_upgrades_rumor_shield_via_live_edit(self, tmp_path):
        db = Database(str(tmp_path / "rumor_upgrade.db"))
        await db.connect()
        pub, mock_bot = _make_publisher()
        updater = LivePostUpdater()
        t0 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
        try:
            initial_caption = (
                "⚔️ <b>دەنگی تەقینەوە لە هەولێر</b>\n\n"
                f"{RUMOR_SHIELD_PREFIX} دەنگی تەقینەوەیەک لە نزیک فڕۆکەخانەی هەولێر بیسترا.\n"
                "━━━━━━━━━━━━━━━\n📂 کوردستان"
            )
            await db.upsert_published_event(
                PublishedEvent(
                    event_fingerprint="fp_rumor_erbil",
                    telegram_chat_id="@KurdishGlobalNews",
                    telegram_message_id=8001,
                    has_media=True,
                    is_breaking=True,
                    source_domains=["t.me/osintdefender"],
                    update_count=0,
                    rendered_text=initial_caption,
                    published_at=t0.isoformat(),
                    last_updated_at=t0.isoformat(),
                )
            )
            corroborating = _make_article(
                title="Reuters confirms explosion near Erbil airport",
                url="https://reuters.com/world/erbil-confirmed",
                source_name="Reuters",
                translated_summary="بەرپرسێکی ئەمنی تەقینەوەکەی نزیک فڕۆکەخانەی هەولێری پشتڕاست کردەوە.",
                fingerprint="fp_rumor_erbil",
            )
            res = await updater.try_apply_live_update(corroborating, db, pub, now=t0 + timedelta(minutes=8))
            assert res.handled is True and res.action == "edited_in_place"
            edited = mock_bot.edit_message_caption.call_args.kwargs["caption"]
            assert RUMOR_SHIELD_PREFIX not in edited
            assert format_confirmed_sources_badge(2) in edited
            assert "✅ پشتڕاستکرایەوە لەلایەن ٢ سەرچاوەوە" in edited

            # 3rd source cleanly updates ٢ -> ٣ without duplicating badge
            third = _make_article(
                title="Al Jazeera reports air defense activation in Erbil",
                url="https://aljazeera.com/news/erbil-3rd",
                source_name="Al Jazeera",
                translated_summary="سیستەمی بەرگریی ئاسمانی لە هەولێر چالاک کرا.",
                fingerprint="fp_rumor_erbil",
            )
            res3 = await updater.try_apply_live_update(third, db, pub, now=t0 + timedelta(minutes=14))
            assert res3.handled is True
            edited3 = mock_bot.edit_message_caption.call_args.kwargs["caption"]
            assert "✅ پشتڕاستکرایەوە لەلایەن ٣ سەرچاوەوە" in edited3
            assert edited3.count("پشتڕاستکرایەوە لەلایەن") == 1
            assert upgrade_rumor_shield_to_confirmed(edited3, 3).count("پشتڕاستکرایەوە لەلایەن") == 1
        finally:
            await db.close()


# ═══════════════════════════════════════════════════════════════════════════
# 4. Auto-Pinned Live Crisis Tracker (bot_state JSON)
# ═══════════════════════════════════════════════════════════════════════════
class TestAutoPinnedCrisisTracker:
    @pytest.mark.asyncio
    async def test_tracker_buffers_pins_at_3_updates_at_4_and_unpins_after_12h(self, tmp_path):
        db = Database(str(tmp_path / "crisis_tracker.db"))
        await db.connect()
        pub, mock_bot = _make_publisher()
        mock_bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=9500))
        tracker = CrisisTracker(min_posts=3, window_hours=2.0, unpin_hours=12.0, timezone_name="Asia/Baghdad")
        t0 = datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc)
        try:
            def _iran_art(idx: int) -> Article:
                return _make_article(
                    title=f"Iran missile strike update {idx}",
                    url=f"https://reuters.com/iran/{idx}",
                    translated_title=f"پێشهاتی نوێی ئێران ژمارە {idx}",
                    is_breaking=True,
                    published_at=(t0 + timedelta(minutes=idx * 10)).isoformat(),
                )

            # Posts 1 & 2 buffered inside bot_state without pinning yet
            r1 = await tracker.record_breaking_post(_iran_art(1), 101, db, pub, now=t0)
            r2 = await tracker.record_breaking_post(_iran_art(2), 102, db, pub, now=t0 + timedelta(minutes=10))
            assert r1.action == "buffered" and r1.post_count == 1
            assert r2.action == "buffered" and r2.post_count == 2
            mock_bot.send_message.assert_not_called()
            mock_bot.pin_chat_message.assert_not_called()

            # Post 3 crosses threshold -> publishes & silently pins
            r3 = await tracker.record_breaking_post(_iran_art(3), 103, db, pub, now=t0 + timedelta(minutes=20))
            assert r3.action == "created_pinned" and r3.tracker_message_id == 9500
            mock_bot.send_message.assert_awaited_once()
            sent_text = mock_bot.send_message.call_args.kwargs["text"]
            assert "🔴 <b>ڕووماڵی تایبەت |" in sent_text
            assert "https://t.me/KurdishGlobalNews/101" in sent_text
            assert "https://t.me/KurdishGlobalNews/103" in sent_text
            mock_bot.pin_chat_message.assert_awaited_once_with(
                chat_id="@KurdishGlobalNews",
                message_id=9500,
                disable_notification=True,
            )

            # Post 4 edits the pinned message in place
            r4 = await tracker.record_breaking_post(_iran_art(4), 104, db, pub, now=t0 + timedelta(minutes=30))
            assert r4.action == "updated" and r4.tracker_message_id == 9500
            mock_bot.edit_message_text.assert_awaited_once()
            edited_tracker = mock_bot.edit_message_text.call_args.kwargs["text"]
            assert "https://t.me/KurdishGlobalNews/104" in edited_tracker

            # Before 12h idle -> NOT unpinned
            assert await tracker.unpin_expired_trackers(db, pub, now=t0 + timedelta(hours=11)) == []
            mock_bot.unpin_chat_message.assert_not_called()

            # After 12h idle -> auto-unpinned & cleared from bot_state
            unpinned = await tracker.unpin_expired_trackers(db, pub, now=t0 + timedelta(hours=13))
            assert unpinned == [r3.cluster_key]
            mock_bot.unpin_chat_message.assert_awaited_once_with(
                chat_id="@KurdishGlobalNews",
                message_id=9500,
            )
            saved_state = await db.get_bot_state(CRISIS_TRACKER_STATE_KEY, default={})
            assert r3.cluster_key not in saved_state
        finally:
            await db.close()

    def test_resolve_crisis_cluster_and_4096_trim(self):
        art = _make_article(
            title="Drone alert in Erbil, Kurdistan",
            url="https://rudaw.net/erbil",
            translated_title="ئاگادارکردنەوەی درۆن لە هەولێر",
        )
        key, label = resolve_crisis_cluster(art)
        assert key == "crisis:☀️" and "کوردستان" in label

        many_posts = [
            {
                "message_id": i,
                "title": "هەواڵی زۆر گرنگی بەپەلە " * 5,
                "published_at": datetime.now(timezone.utc).isoformat(),
            }
            for i in range(1, 80)
        ]
        rendered = format_crisis_tracker_message("🇮🇷 ئێران", many_posts)
        assert len(rendered) <= TEXT_MESSAGE_LIMIT
        assert "t.me/KurdishGlobalNews/79" in rendered


# ═══════════════════════════════════════════════════════════════════════════
# 5. Weekly Telethon Analytics Report (`--weekly-report`)
# ═══════════════════════════════════════════════════════════════════════════
class TestWeeklyAnalyticsReport:
    def test_cli_parses_weekly_report_flag(self):
        args = bot_main.parse_args(["--weekly-report"])
        assert args.weekly_report is True

    @pytest.mark.asyncio
    async def test_analytics_join_formatting_and_graceful_fallbacks(self, tmp_path):
        db = Database(str(tmp_path / "weekly.db"))
        await db.connect()
        try:
            now = datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc)
            # Seed DB articles with telegram_message_id and source_name
            for mid, src, title in (
                (11, "Reuters", "هەواڵی یەکەم"),
                (12, "Al Jazeera", "هەواڵی دووەم"),
                (13, "Reuters", "هەواڵی سێیەم"),
            ):
                a = Article(
                    original_url=f"https://example.com/{mid}",
                    canonical_url=f"https://example.com/{mid}",
                    original_title=title,
                    translated_title=title,
                    source_name=src,
                    status="PUBLISHED",
                    telegram_message_id=mid,
                    published_at=(now - timedelta(hours=mid)).isoformat(),
                )
                aid = await db.insert_article(a)
                await db.update_article_status(
                    aid,
                    "PUBLISHED",
                    telegram_message_id=mid,
                    published_at=(now - timedelta(hours=mid)).isoformat(),
                )

            posts = [
                ChannelPostStat(11, now - timedelta(days=1), "هەواڵی یەکەم", views=1200, forwards=50),
                ChannelPostStat(12, now - timedelta(days=2), "هەواڵی دووەم", views=800, forwards=20),
                ChannelPostStat(13, now - timedelta(days=3), "هەواڵی سێیەم", views=600, forwards=10),
            ]
            enriched = await join_posts_with_db_sources(posts, db, hours=168)
            assert [p.source_name for p in enriched] == ["Reuters", "Al Jazeera", "Reuters"]

            analytics = build_weekly_analytics(enriched, days=7, channel_username="KurdishGlobalNews")
            assert analytics.total_posts == 3
            assert analytics.total_views == 2600
            assert analytics.total_forwards == 80
            assert analytics.top_posts[0].message_id == 11
            assert analytics.top_sources[0][0] == "Reuters"

            report = format_weekly_report_sorani(analytics)
            assert "ڕاپۆرتی هەفتانەی کەناڵ" in report
            assert "https://t.me/KurdishGlobalNews/11" in report
            assert "Reuters" in report
            assert "UTC+3" in report

            # Graceful failure when ADMIN_CHAT_ID unset or equals public channel
            assert await send_weekly_report(db, admin_chat_id="", channel_id="@KurdishGlobalNews") is False
            assert await send_weekly_report(db, admin_chat_id="@KurdishGlobalNews", channel_id="@KurdishGlobalNews") is False

            # Graceful failure when Telethon credentials are unset
            with patch("monitoring.weekly_report.is_telethon_configured", return_value=False):
                fetched, reason = await fetch_weekly_channel_posts()
                assert fetched == [] and reason == "telethon_unconfigured"

            # Full happy-path send with mocked Telethon client + Bot
            fake_msgs = [
                SimpleNamespace(
                    id=11,
                    date=now - timedelta(days=1),
                    message="هەواڵی یەکەم\nپوختەی هەواڵ",
                    views=1200,
                    forwards=50,
                    media=None,
                )
            ]
            fake_client = MagicMock()
            fake_client.connect = AsyncMock()
            fake_client.get_entity = AsyncMock(return_value="@KurdishGlobalNews")
            fake_client.get_messages = AsyncMock(return_value=fake_msgs)
            fake_client.disconnect = AsyncMock()

            fake_bot = MagicMock()
            fake_bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=999))

            with patch("monitoring.weekly_report.is_telethon_configured", return_value=True), \
                 patch("monitoring.weekly_report.get_telethon_credentials", return_value=(12345, "hash", "sess")):
                ok = await send_weekly_report(
                    db,
                    days=7,
                    admin_chat_id="123456789",
                    channel_id="@KurdishGlobalNews",
                    bot=fake_bot,
                    client_factory=lambda *a: fake_client,
                )
            assert ok is True
            fake_bot.send_message.assert_awaited_once()
            dm_kwargs = fake_bot.send_message.call_args.kwargs
            assert dm_kwargs["chat_id"] == "123456789"
            assert dm_kwargs["disable_notification"] is True
            assert "ڕاپۆرتی هەفتانەی کەناڵ" in dm_kwargs["text"]
        finally:
            await db.close()
