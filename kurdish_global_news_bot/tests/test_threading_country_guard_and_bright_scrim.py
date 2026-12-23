"""
Regression and feature unit tests for:
  1. Strict Country/Region & Entity Gate for Story Threading (`reply_to_message_id`):
     - Kuwait air-raid / drone breaking post NEVER matches or replies to a recent Russia/Ukraine drone post
       (across English, Sorani Kurdish, Arabic, literal emoji flags, and shared US superpower mentions).
     - Generic conflict/news words alone (`drone`, `missile`, `air defense`, `strike`, `attack`,
       `درۆن`, `مووشەک`, `هێرش`, `بەرگری`, etc.) NEVER trigger a thread reply without a matching
       country, city, or named entity.
     - Genuine follow-up about the SAME country/event (e.g. Kuwait air defense follow-up) properly
       skips unrelated countries and replies to the Kuwait root post (`reply_to_message_id`).
  2. High-Contrast Bottom Scrim for Bright / White Document Images (`processing/card_generator.py`):
     - Pure white `(255, 255, 255)` synthetic images & simulated white press-release graphics trigger
       the strong ~94% opaque near-black scrim across the bottom headline zone for crisp white text contrast.
     - Dark/medium photos (luminance <= 150) retain the standard gradient without over-darkening mid-frame.
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image, ImageDraw, ImageStat

from config import ArticleStatus
from core.duplicate_detector import DuplicateDetector
from core.importance_ranker import RelevanceEvaluation
from core.pipeline import ArticlePipeline
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from processing.card_generator import (
    BRIGHT_BOTTOM_LUMINANCE_THRESHOLD,
    NewsCardGenerator,
)
from processing.deduplicator import (
    OUTCOME_NEW_STORY,
    OUTCOME_THREAD_UPDATE,
    SemanticDeduplicator,
    check_threading_country_and_entity_guard,
    deduplicate_in_batch_clusters,
    extract_post_countries,
    has_country_mismatch,
)
from processing.live_event_updater import LivePostUpdater
from storage.database import Database
from storage.models import Article, PublishedEvent
from tg_bot.publisher import TelegramPublisher


def _make_article(
    *,
    title: str,
    url: str,
    summary: str = "",
    translated_title: str = "",
    translated_summary: str = "",
    source_name: str = "Reuters",
    category: str = "military_conflict",
    event_key: str = "",
    event_entities: list[str] | None = None,
    score: float = 9.2,
    is_breaking: bool = True,
    hours_ago: float = 0.05,
    status: str = ArticleStatus.DISCOVERED,
    telegram_message_id: int | None = None,
    thread_root_message_id: int | None = None,
) -> Article:
    ts = (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat()
    art = Article(
        original_url=url,
        canonical_url=Article.canonicalize_url(url),
        original_title=title,
        normalized_title=Article.normalize_title(title),
        original_summary=summary or f"{title}. Officials monitored ongoing developments closely.",
        translated_title=translated_title,
        translated_summary=translated_summary,
        source_name=source_name,
        category=category,
        publication_date=ts,
        discovered_at=ts,
        published_at=ts if status == ArticleStatus.PUBLISHED else None,
        status=status,
        importance_score=score,
        is_breaking=is_breaking,
        telegram_message_id=telegram_message_id,
        thread_root_message_id=thread_root_message_id,
        event_key=event_key,
        event_entities=list(event_entities or []),
    )
    art.compute_content_hash()
    art.compute_event_fingerprint()
    return art


@pytest.fixture
async def temp_db(tmp_path):
    db = Database(str(tmp_path / "test_country_guard.db"))
    await db.connect()
    yield db
    await db.close()


class TestStrictCountryRegionThreadingGuard:
    """Hard country/entity guard preventing cross-country thread replies (Kuwait vs Russia/Ukraine)."""

    @pytest.mark.asyncio
    async def test_kuwait_air_raid_drone_post_never_matches_russia_ukraine_drone_post(self, temp_db):
        now_minus_30m = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        russia_ukraine_history = [
            {
                "id": 501,
                "source_name": "Reuters",
                "original_title": "Russia air defense intercepts 14 Ukrainian drones overnight amid air-raid alerts",
                "original_summary": "Russian defense authorities said air defense systems downed 14 Ukrainian drones over Belgorod and Ryazan.",
                "translated_title": "بەرگریی ئاسمانی ڕووسیا ١٤ درۆنی ئۆکراینی خستە خوارەوە",
                "translated_summary": "وەزارەتی بەرگریی ڕووسیا ڕایگەیاند سیستەمی بەرگریی ئاسمانی ١٤ درۆنی ئۆکراینی لە ئاسمانی ڕیازان تێکشکاندووە.",
                "category": "military_conflict",
                "published_at": now_minus_30m,
                "discovered_at": now_minus_30m,
                "telegram_message_id": 9101,
                "thread_root_message_id": None,
                "event_key": "russia_ukraine_drone_air_defense_interception",
                "event_entities": ["russia", "ukraine", "drone", "air_defense", "interception"],
            }
        ]

        # 1. Breaking Kuwait air-raid / drone post (🇰🇼/🇮🇷/🇺🇸) vs Russia/Ukraine (🇷🇺/🇺🇦)
        kuwait_breaking = _make_article(
            title="Breaking: Air-raid sirens sound in Kuwait as air defense intercepts incoming drones amid Iran-US tensions",
            url="https://aljazeera.com/news/kuwait-air-raid-sirens-1",
            summary="Kuwaiti authorities confirmed air-raid sirens activated and air defenses intercepted drones near US bases amid escalation with Iran.",
            translated_title="بەپەلە | زەنگی ئاگادارکردنەوە لە کوەیت لێدرا و بەرگریی ئاسمانی چەند درۆنێکی خستە خوارەوە",
            translated_summary="بەرپرسانی کوەیت ڕایانگەیاند سیستەمی بەرگریی ئاسمانی لە نزیک بنکەکانی ئەمریکا لە کوەیت درۆنەکانی تێکشکاندووە لە کاتی گرژییەکانی ئێراندا.",
            event_key="kuwait_drone_air_defense_interception",
            event_entities=["kuwait", "iran", "us", "drone", "air_defense", "interception"],
            score=9.5,
            is_breaking=True,
        )

        assert extract_post_countries(kuwait_breaking) == {"🇰🇼", "🇮🇷", "🇺🇸"}
        assert extract_post_countries(russia_ukraine_history[0]) == {"🇷🇺", "🇺🇦"}
        assert has_country_mismatch(kuwait_breaking, russia_ukraine_history[0]) is True

        dedup = SemanticDeduplicator(temp_db)
        res_dup = await dedup.check_duplicate(kuwait_breaking, recent_history=russia_ukraine_history)
        res_ev = await dedup.check_event_match(kuwait_breaking, recent_history=russia_ukraine_history)
        res_post = await dedup.check_post_translation_duplicate(kuwait_breaking, recent_history=russia_ukraine_history)

        for res in (res_dup, res_ev, res_post):
            assert res.classification == OUTCOME_NEW_STORY
            assert res.is_duplicate is False
            assert res.thread_root_message_id is None

        # 2. Even if both posts incidentally mention the US (🇺🇸), disjoint theaters (🇰🇼/🇮🇷 vs 🇷🇺/🇺🇦) stay blocked
        ru_ua_with_us = dict(
            russia_ukraine_history[0],
            original_summary="Russian air defense downed Ukrainian drones; Washington and US officials monitored the strike.",
        )
        assert has_country_mismatch(kuwait_breaking, ru_ua_with_us) is True
        res_us = await dedup.check_duplicate(kuwait_breaking, recent_history=[ru_ua_with_us])
        assert res_us.classification == OUTCOME_NEW_STORY
        assert res_us.thread_root_message_id is None

        # 3. Literal emoji flags alone (🇰🇼🇮🇷🇺🇸 vs 🇷🇺🇺🇦) also enforce hard country block
        emoji_ru = {
            "id": 502,
            "original_title": "🇷🇺🇺🇦 Air defenses intercept drones overnight",
            "translated_title": "🇷🇺🇺🇦 بەرگریی ئاسمانی ژمارەیەک درۆنی خستە خوارەوە",
            "published_at": now_minus_30m,
            "telegram_message_id": 9102,
            "thread_root_message_id": None,
        }
        emoji_kw = _make_article(
            title="🇰🇼🇮🇷🇺🇸 Air defenses intercept drones overnight, 2 wounded",
            url="https://example.com/emoji-kw",
            translated_title="🇰🇼🇮🇷🇺🇸 بەرگریی ئاسمانی ژمارەیەک درۆنی خستە خوارەوە و ٢ کەس برینداربوون",
        )
        res_emoji = await dedup.check_duplicate(emoji_kw, recent_history=[emoji_ru])
        assert res_emoji.classification == OUTCOME_NEW_STORY
        assert res_emoji.thread_root_message_id is None

        # 4. Arabic demonym variants (الكويتي vs الروسي/الأوكرانية) are also strictly separated
        ar_ru = {
            "id": 503,
            "original_title": "الدفاع الجوي الروسي يسقط مسيرات أوكرانية خلال هجوم ليلي",
            "published_at": now_minus_30m,
            "telegram_message_id": 9103,
            "thread_root_message_id": None,
        }
        ar_kw = _make_article(
            title="عاجل | الدفاع الجوي الكويتي يعترض مسيرات بعد تفعيل صفارات الإنذار وإصابة جنديين",
            url="https://example.com/ar-kw",
        )
        assert extract_post_countries(ar_ru) == {"🇷🇺", "🇺🇦"}
        assert extract_post_countries(ar_kw) == {"🇰🇼"}
        res_ar = await dedup.check_duplicate(ar_kw, recent_history=[ar_ru])
        assert res_ar.classification == OUTCOME_NEW_STORY
        assert res_ar.thread_root_message_id is None

        # 5. In-batch clustering must also never merge Kuwait with Russia/Ukraine
        ru_art = _make_article(
            title="Air defense intercepts incoming drones over Russia",
            url="https://reuters.com/ru-drone-batch",
            translated_title="بەرگریی ئاسمانی ژمارەیەک درۆنی لە ئاسمانی ڕووسیا خستە خوارەوە",
        )
        kw_art = _make_article(
            title="Air defense intercepts incoming drones over Kuwait",
            url="https://reuters.com/kw-drone-batch",
            translated_title="بەرگریی ئاسمانی ژمارەیەک درۆنی لە ئاسمانی کوەیت خستە خوارەوە",
        )
        winners, dropped = deduplicate_in_batch_clusters([ru_art, kw_art])
        assert len(winners) == 2
        assert dropped == []

        # 6. Pre-earmarked invalid thread_root_message_id pointing to Russia/Ukraine is cleared post-translation
        kuwait_breaking.thread_root_message_id = 9101
        kuwait_breaking.is_thread_update = True
        res_recheck = await dedup.check_post_translation_duplicate(
            kuwait_breaking, recent_history=russia_ukraine_history
        )
        assert res_recheck.classification == OUTCOME_NEW_STORY
        assert res_recheck.thread_root_message_id is None

    @pytest.mark.asyncio
    async def test_pipeline_kuwait_breaking_post_does_not_set_reply_to_russia_ukraine_post(self, temp_db):
        """End-to-end regression: Kuwait breaking drone/siren post publishes WITHOUT reply_to_message_id to Russia/Ukraine."""
        ru_root = _make_article(
            title="Air defenses intercept incoming drones over Russia amid Ukraine attack",
            url="https://reuters.com/world/ru-ua-drones-root",
            summary="Russian air defense batteries intercepted Ukrainian drones overnight across western border regions.",
            translated_title="بەرگریی ئاسمانی ڕووسیا درۆنەکانی ئۆکراینای خستە خوارەوە",
            translated_summary="سیستەمی بەرگریی ئاسمانی ڕووسیا ژمارەیەک درۆنی ئۆکراینی لە ئاسمانی ناوچە سنوورییەکان تێکشکاند.",
            event_key="russia_ukraine_drone_interception",
            event_entities=["russia", "ukraine", "drone", "air_defense"],
            hours_ago=0.6,
            status=ArticleStatus.PUBLISHED,
            telegram_message_id=9101,
        )
        ru_id = await temp_db.insert_article(ru_root)
        await temp_db.update_article_status(
            ru_id,
            ArticleStatus.PUBLISHED,
            telegram_message_id=9101,
            published_at=ru_root.published_at,
        )

        # Near-parallel headline phrasing differing in country (Kuwait vs Russia/Ukraine)
        kw_post = _make_article(
            title="Air defenses intercept incoming drones over Kuwait after air-raid sirens sound",
            url="https://aljazeera.com/news/kuwait-sirens-breaking",
            summary="Kuwait activated air-raid sirens across multiple districts as air defenses intercepted hostile drones amid regional escalation, with civil defense teams issuing emergency shelter guidance.",
            source_name="Al Jazeera",
            hours_ago=0.05,
        )
        kw_post.id = await temp_db.insert_article(kw_post)

        # Even DuplicateDetector fuzzy check must NOT falsely drop Kuwait against Russia/Ukraine
        dd = DuplicateDetector(temp_db)
        is_dup, _ = await dd.is_duplicate(kw_post)
        assert is_dup is False

        mock_bot = AsyncMock()
        mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=9155))
        mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=9155))

        publisher = TelegramPublisher()
        publisher._channel_id = "@KurdishGlobalNews"
        publisher._bot = mock_bot
        publisher._image_handler.download_image = AsyncMock(return_value=None)

        pipeline = ArticlePipeline(temp_db, publisher, HealthMonitor(), Metrics())
        pipeline._semantic_dedup = SemanticDeduplicator(temp_db)

        with patch.object(
            pipeline._ranker,
            "evaluate_global_relevance",
            new=AsyncMock(
                return_value=RelevanceEvaluation(
                    score=9,
                    is_breaking=True,
                    category="military_conflict",
                    reason="Kuwait air-raid sirens and drone interception",
                    passed=True,
                    event_key="kuwait_drone_air_defense_alert",
                    event_entities=["kuwait", "drone", "air_defense", "sirens"],
                )
            ),
        ), patch.object(
            pipeline._extractor,
            "fetch_article_content_and_image",
            new=AsyncMock(return_value=("", None)),
        ), patch.object(
            pipeline._translator,
            "translate_article",
            new=AsyncMock(
                return_value=(
                    "زەنگی ئاگادارکردنەوە لە کوەیت لێدرا و بەرگریی ئاسمانی درۆنەکانی خستە خوارەوە",
                    "بەرپرسانی کوەیت ڕایانگەیاند سیستەمی بەرگریی ئاسمانی لە کاتی لێدانی زەنگی ئاگادارکردنەوەدا ژمارەیەک درۆنی تێکشکاندووە.",
                )
            ),
        ):
            published = await pipeline.process_article(kw_post)

        assert published is True
        mock_bot.send_message.assert_awaited_once()
        send_kwargs = mock_bot.send_message.call_args.kwargs
        assert "reply_to_message_id" not in send_kwargs

        saved = await temp_db.get_article_by_canonical_url(kw_post.canonical_url)
        assert saved is not None
        assert saved.telegram_message_id == 9155
        assert saved.thread_root_message_id is None

    @pytest.mark.asyncio
    async def test_live_post_updater_blocks_cross_country_event_collision(self, temp_db):
        now = datetime.now(timezone.utc)
        await temp_db.upsert_published_event(
            PublishedEvent(
                event_fingerprint="fp_collision_test",
                telegram_chat_id="@KurdishGlobalNews",
                telegram_message_id=9101,
                has_media=True,
                is_breaking=True,
                source_domains=["reuters.com"],
                update_count=0,
                rendered_text="🇷🇺🇺🇦 <b>بەرگریی ئاسمانی ڕووسیا درۆنەکانی ئۆکراینای خستە خوارەوە</b>",
                published_at=now.isoformat(),
                last_updated_at=now.isoformat(),
            )
        )
        kw_art = _make_article(
            title="Kuwait air defense intercepts drones after sirens",
            url="https://aljazeera.com/news/kuwait-live-collision",
            translated_title="بەرگریی ئاسمانی کوەیت چەند درۆنێکی خستە خوارەوە",
            translated_summary="دەنگی زەنگی ئاگادارکردنەوە لە کوەیت بیسترا.",
        )
        kw_art.event_fingerprint = "fp_collision_test"

        pub = MagicMock()
        pub._channel_id = "@KurdishGlobalNews"
        pub.edit_live_post = AsyncMock(return_value=(True, "ok"))
        pub.send_live_update_reply = AsyncMock(return_value=9999)

        updater = LivePostUpdater()
        res = await updater.try_apply_live_update(kw_art, temp_db, pub, now=now)
        assert res.handled is False
        assert res.reason == "country_mismatch"
        pub.edit_live_post.assert_not_called()
        pub.send_live_update_reply.assert_not_called()

    @pytest.mark.asyncio
    async def test_generic_conflict_words_alone_never_trigger_thread_reply(self, temp_db):
        """Generic words (drone, missile, air defense, strike, attack, درۆن, مووشەک, هێرش, بەرگری) alone MUST NOT reply."""
        now_minus_40m = (datetime.now(timezone.utc) - timedelta(minutes=40)).isoformat()
        dedup = SemanticDeduplicator(temp_db)

        # 1. English generic-only pair
        en_hist = [
            {
                "id": 601,
                "original_title": "Air defense intercepts drones during missile strike and attack alert",
                "original_summary": "Military forces activated air defense systems against incoming drones and missiles.",
                "translated_title": "بەرگریی ئاسمانی لە کاتی هێرشی مووشەکیدا درۆنەکانی تێکشکاند",
                "translated_summary": "سیستەمی بەرگریی ئاسمانی ژمارەیەک درۆن و مووشەکی خستە خوارەوە.",
                "published_at": now_minus_40m,
                "telegram_message_id": 9301,
                "thread_root_message_id": None,
                "event_key": "drone_missile_air_defense_attack",
                "event_entities": ["drone", "missile", "air_defense", "strike", "attack"],
            }
        ]
        en_cand = _make_article(
            title="Breaking: Air defense intercepts 5 drones in fresh missile strike and attack, 3 wounded",
            url="https://example.com/generic-en-2",
            summary="Official statement confirmed air defense downed 5 drones during a second wave missile attack with 3 wounded.",
            translated_title="بەپەلە | بەرگریی ئاسمانی ٥ درۆنی لە کاتی هێرشێکی مووشەکیی نوێدا خستە خوارەوە و ٣ کەس برینداربوون",
            translated_summary="بەپێی بەیاننامەی فەرمی لە کاتی هێرشی درۆن و مووشەکدا سێ کەس برینداربوون.",
            event_key="drone_missile_air_defense_attack",
            event_entities=["drone", "missile", "air_defense", "strike", "attack"],
        )

        guard_ok, guard_reason = check_threading_country_and_entity_guard(en_cand, en_hist[0])
        assert guard_ok is False
        assert "generic_conflict_terms_only" in guard_reason

        for res in (
            await dedup.check_duplicate(en_cand, recent_history=en_hist),
            await dedup.check_event_match(en_cand, recent_history=en_hist),
            await dedup.check_post_translation_duplicate(en_cand, recent_history=en_hist),
        ):
            assert res.classification == OUTCOME_NEW_STORY
            assert res.is_duplicate is False
            assert res.thread_root_message_id is None

        # 2. Sorani Kurdish generic-only pair
        ckb_hist = [
            {
                "id": 602,
                "original_title": "بەرگریی ئاسمانی درۆن و مووشەکی لە کاتی هێرشدا تێکشکاند",
                "translated_title": "بەرگریی ئاسمانی درۆن و مووشەکی لە کاتی هێرشدا تێکشکاند",
                "translated_summary": "دەنگی تەقینەوە و زەنگی ئاگادارکردنەوە بیسترا و بەرگریی ئاسمانی وەڵامی هێرشەکەی دایەوە.",
                "published_at": now_minus_40m,
                "telegram_message_id": 9302,
                "thread_root_message_id": None,
            }
        ]
        ckb_cand = _make_article(
            title="بەپەلە | زەنگی ئاگادارکردنەوە لێدرا و بەرگریی ئاسمانی ٦ درۆن و مووشەکی خستە خوارەوە، ٤ کەس برینداربوون",
            url="https://example.com/generic-ckb-2",
            translated_title="بەپەلە | زەنگی ئاگادارکردنەوە لێدرا و بەرگریی ئاسمانی ٦ درۆن و مووشەکی خستە خوارەوە، ٤ کەس برینداربوون",
            translated_summary="بەیاننامەی فەرمی پشتڕاستی کردەوە چوار کەس لە کاتی هێرشی درۆن و مووشەکیدا برینداربوون.",
        )
        res_ckb = await dedup.check_post_translation_duplicate(ckb_cand, recent_history=ckb_hist)
        assert res_ckb.classification == OUTCOME_NEW_STORY
        assert res_ckb.thread_root_message_id is None

        # 3. Arabic generic-only pair
        ar_hist = [
            {
                "id": 603,
                "original_title": "الدفاع الجوي يعترض طائرة مسيرة وصاروخ خلال هجوم جوي",
                "published_at": now_minus_40m,
                "telegram_message_id": 9303,
                "thread_root_message_id": None,
            }
        ]
        ar_cand = _make_article(
            title="عاجل | تفعيل صفارات الإنذار والدفاع الجوي يسقط 3 مسيرات وصواريخ في هجوم جديد وإصابة 4 أشخاص",
            url="https://example.com/generic-ar-2",
        )
        res_ar = await dedup.check_duplicate(ar_cand, recent_history=ar_hist)
        assert res_ar.classification == OUTCOME_NEW_STORY
        assert res_ar.thread_root_message_id is None

    @pytest.mark.asyncio
    async def test_positive_kuwait_follow_up_replies_to_kuwait_root_and_ignores_russia_ukraine(self, temp_db):
        """Positive test: genuine Kuwait air-defense follow-up skips Russia/Ukraine and replies to Kuwait root."""
        ru_root = _make_article(
            title="Russia air defense intercepts 14 Ukrainian drones overnight",
            url="https://reuters.com/world/ru-ua-newer",
            summary="Russian air defenses shot down 14 Ukrainian drones near Belgorod.",
            translated_title="بەرگریی ئاسمانی ڕووسیا ١٤ درۆنی ئۆکراینی خستە خوارەوە",
            translated_summary="سیستەمی بەرگریی ئاسمانی ڕووسیا ١٤ درۆنی ئۆکراینی تێکشکاند.",
            event_key="russia_ukraine_drone_interception",
            event_entities=["russia", "ukraine", "drone", "air_defense"],
            hours_ago=0.3,
            status=ArticleStatus.PUBLISHED,
            telegram_message_id=9101,
        )
        ru_id = await temp_db.insert_article(ru_root)
        await temp_db.update_article_status(
            ru_id, ArticleStatus.PUBLISHED, telegram_message_id=9101, published_at=ru_root.published_at
        )

        kw_root = _make_article(
            title="Air-raid sirens sound across Kuwait amid incoming drone alert",
            url="https://aljazeera.com/news/kuwait-siren-root",
            summary="Emergency sirens activated across Kuwait following reports of approaching hostile drones.",
            translated_title="زەنگی ئاگادارکردنەوە لە کوەیت لێدرا بەهۆی مەترسی درۆنەوە",
            translated_summary="بەرپرسان ڕایانگەیاند زەنگی ئاگادارکردنەوە لە چەند ناوچەیەکی کوەیت چالاک کراوە.",
            event_key="kuwait_air_defense_drone_alert",
            event_entities=["kuwait", "sirens", "drone", "air_defense"],
            hours_ago=0.9,  # 54 minutes ago (> 20m cooldown)
            status=ArticleStatus.PUBLISHED,
            telegram_message_id=9200,
        )
        kw_id = await temp_db.insert_article(kw_root)
        await temp_db.update_article_status(
            kw_id, ArticleStatus.PUBLISHED, telegram_message_id=9200, published_at=kw_root.published_at
        )

        # Genuine follow-up about the SAME Kuwait event with new confirmed interception figures & casualties!
        kw_followup = _make_article(
            title="Kuwait Defense Ministry confirms air defenses intercepted 4 drones with 2 wounded",
            url="https://bbc.com/news/kuwait-air-defense-followup",
            summary="Kuwait's Defense Ministry issued an official statement confirming air defense batteries intercepted 4 hostile drones and 2 soldiers were wounded while emergency crews inspected debris sites.",
            source_name="BBC",
            score=8.6,
            is_breaking=False,
            hours_ago=0.05,
        )
        kw_followup.id = await temp_db.insert_article(kw_followup)

        # 1. Direct deduplicator verification (even without pre-populated event_key!)
        dedup = SemanticDeduplicator(temp_db)
        direct_res = await dedup.check_duplicate(kw_followup)
        assert direct_res.classification == OUTCOME_THREAD_UPDATE
        assert direct_res.is_duplicate is False
        assert direct_res.thread_root_message_id == 9200

        # 2. Full end-to-end ArticlePipeline -> TelegramPublisher verification
        mock_bot = AsyncMock()
        mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=9205))
        mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=9205))

        publisher = TelegramPublisher()
        publisher._channel_id = "@KurdishGlobalNews"
        publisher._bot = mock_bot
        publisher._image_handler.download_image = AsyncMock(return_value=None)

        pipeline = ArticlePipeline(temp_db, publisher, HealthMonitor(), Metrics())
        pipeline._semantic_dedup = SemanticDeduplicator(temp_db)

        with patch.object(
            pipeline._ranker,
            "evaluate_global_relevance",
            new=AsyncMock(
                return_value=RelevanceEvaluation(
                    score=8,
                    is_breaking=False,
                    category="military_conflict",
                    reason="Kuwait Defense Ministry interception update",
                    passed=True,
                    event_key="kuwait_air_defense_drone_alert",
                    event_entities=["kuwait", "air_defense", "drones", "casualties"],
                    update_type="official_response",
                )
            ),
        ), patch.object(
            pipeline._extractor,
            "fetch_article_content_and_image",
            new=AsyncMock(return_value=("", None)),
        ), patch.object(
            pipeline._translator,
            "translate_article",
            new=AsyncMock(
                return_value=(
                    "وەزارەتی بەرگریی کوەیت پشتڕاستی کردەوە ٤ درۆن تێکشکێنران و ٢ کەس برینداربوون",
                    "وەزارەتی بەرگریی کوەیت لە بەیاننامەیەکدا پشتڕاستی کردەوە سیستەمی بەرگریی ئاسمانی ٤ درۆنی خستووەتە خوارەوە و ٢ سەرباز برینداربوون.",
                )
            ),
        ):
            ok = await pipeline.process_article(kw_followup)

        assert ok is True
        mock_bot.send_message.assert_awaited_once()
        send_kwargs = mock_bot.send_message.call_args.kwargs
        assert send_kwargs["reply_to_message_id"] == 9200
        assert send_kwargs["allow_sending_without_reply"] is True

        saved = await temp_db.get_article_by_canonical_url(kw_followup.canonical_url)
        assert saved is not None
        assert saved.telegram_message_id == 9205
        assert saved.thread_root_message_id == 9200


class TestBrightWhiteImageHighContrastBottomScrim:
    """Verify adaptive high-contrast bottom scrim (~94% opaque near-black) on bright/white document images."""

    @staticmethod
    def _encode_image_bytes(img: Image.Image) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    @staticmethod
    def _region_mean_luminance(img: Image.Image, box: tuple[int, int, int, int]) -> float:
        return float(ImageStat.Stat(img.crop(box).convert("L")).mean[0])

    @pytest.mark.parametrize(
        ("src_w", "src_h", "expected_size"),
        [
            (1280, 720, (1280, 720)),
            (1080, 1080, (1080, 1080)),
            (1080, 1350, (1080, 1350)),
        ],
    )
    def test_pure_white_synthetic_image_bottom_headline_zone_strongly_darkened(
        self, src_w: int, src_h: int, expected_size: tuple[int, int]
    ):
        white_src = Image.new("RGB", (src_w, src_h), (255, 255, 255))
        assert NewsCardGenerator._measure_bottom_luminance(white_src) > BRIGHT_BOTTOM_LUMINANCE_THRESHOLD

        # 1. Verify _apply_bottom_gradient reaches ~94% opaque near-black across bottom 35%
        scrimmed = NewsCardGenerator._apply_bottom_gradient(white_src.convert("RGBA"))
        w, h = scrimmed.size
        bottom_35_top = int(h * 0.65)
        scrim_bottom_lum = self._region_mean_luminance(scrimmed, (0, bottom_35_top, w, h))
        assert scrim_bottom_lum < 30.0, (
            f"Expected bright-image scrim to darken white bottom 35% to ~94% opaque near-black (<30 lum), "
            f"got {scrim_bottom_lum:.1f}"
        )

        # Upper portion below top vignette remains bright (document header stays visible)
        upper_lum = self._region_mean_luminance(scrimmed, (150, int(h * 0.20), w - 150, int(h * 0.30)))
        assert upper_lum > 220.0

        # 2. Full card render with white Sorani headline & breaking pills on pure white (255, 255, 255) image
        generator = NewsCardGenerator()
        art = Article(
            translated_title="بەپەلە | زەنگی ئاگادارکردنەوە لە کوەیت لێدرا و سیستەمی بەرگریی ئاسمانی چالاک کرا",
            category="military_conflict",
            source_name="Reuters",
            is_breaking=True,
        )
        card_bytes = generator.render_card_sync(
            art, image_bytes=self._encode_image_bytes(white_src), is_breaking=True
        )
        with Image.open(io.BytesIO(card_bytes)) as rendered:
            assert rendered.size == expected_size
            rw, rh = rendered.size
            # Left margin strip beside/behind the right-aligned Sorani headline stays deeply darkened (<35 lum)
            bg_strip_lum = self._region_mean_luminance(
                rendered, (10, int(rh * 0.66), 44, int(rh * 0.90))
            )
            assert bg_strip_lum < 35.0, (
                f"Expected dark high-contrast background behind headline (<35 lum), got {bg_strip_lum:.1f}"
            )
            # Overall bottom 35% headline zone (even including rendered white glyphs) stays strongly darkened (<75 lum)
            full_bottom_lum = self._region_mean_luminance(rendered, (0, int(rh * 0.65), rw, rh))
            assert full_bottom_lum < 75.0, (
                f"Expected bottom headline zone overall luminance < 75, got {full_bottom_lum:.1f}"
            )

    def test_bright_press_release_document_with_black_text_masked_under_headline_zone(self):
        """Simulated white press-release graphic with black text lines is heavily suppressed behind our white headline."""
        doc = Image.new("RGB", (1280, 720), (252, 252, 252))
        d = ImageDraw.Draw(doc)
        # Draw dense dark "press release" text bars across the entire page including the bottom 35%
        for y in range(120, 700, 26):
            d.rectangle([(90, y), (1190, y + 8)], fill=(15, 15, 15))

        bottom_lum = NewsCardGenerator._measure_bottom_luminance(doc)
        assert bottom_lum > BRIGHT_BOTTOM_LUMINANCE_THRESHOLD

        scrimmed = NewsCardGenerator._apply_bottom_gradient(doc.convert("RGBA")).convert("L")
        bottom_crop = scrimmed.crop((90, int(720 * 0.65), 1190, 700))
        stat = ImageStat.Stat(bottom_crop)
        min_l, max_l = stat.extrema[0]
        # Underlying black-on-white document text contrast (237 gray levels) must be crushed to <= 25 gray levels!
        assert stat.mean[0] < 30.0
        assert (max_l - min_l) <= 25, (
            f"Expected underlying black-on-white press-release text contrast to be suppressed (<=25), got {max_l - min_l}"
        )

    def test_dark_photo_below_luminance_threshold_keeps_standard_gradient(self):
        """Dark/normal source photos (luminance <= 150) keep standard gradient without over-darkening mid-frame."""
        dark_blue = Image.new("RGB", (1280, 720), (35, 70, 125))
        assert NewsCardGenerator._measure_bottom_luminance(dark_blue) <= BRIGHT_BOTTOM_LUMINANCE_THRESHOLD

        scrimmed = NewsCardGenerator._apply_bottom_gradient(dark_blue.convert("RGBA"))
        # At y=340 (47% from top): standard gradient starts at 45% (alpha ~3), whereas bright scrim would already be heavy!
        r, g, b = scrimmed.getpixel((640, 340))[:3]
        assert b > 100 and b > r + 60
