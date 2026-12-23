"""
Mocked, zero-network regression tests for three live GitHub Actions filtering/dedup bugs:
  1. False-positive local cross-source duplicate blocking (`score=0.72, jaccard=0.00`)
     on generic conflict + superpower anchors (US strikes in Cuba vs. IRGC Baghdad-Basra drone strike).
  2. `[THREAD GUARD]` fallthrough marking distinct cross-country / generic-only articles as
     `SKIPPED [Duplicate Event]` instead of allowing them through as standalone new posts.
  3. `banned_technology` substring leak (`'ai'` in `'said'`/`'campaign'`/`'against'`/`'AIPAC'`)
     rejecting political news ("Outgoing Rep. Dan Goldman (D-NY) ... Gaza"), plus Iraq/KRG
     official holiday editorial-prompt & pre-filter allowance.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from config import ArticleStatus
from core.duplicate_detector import DuplicateDetector
from core.importance_ranker import (
    BATCH_RELEVANCE_SYSTEM_PROMPT,
    GLOBAL_RELEVANCE_SYSTEM_PROMPT,
    RelevanceEvaluation,
    check_pre_filter_off_topic,
    is_strictly_military_or_political,
    normalize_category,
)
from core.pipeline import ArticlePipeline
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from processing.deduplicator import (
    OUTCOME_NEW_STORY,
    SemanticDeduplicator,
    has_country_mismatch,
)
from processing.extractor import ArticleExtractor
from sources.base import RawArticle
from storage.database import Database
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


def _make_article(
    *,
    title: str,
    url: str,
    summary: str = "",
    translated_title: str = "",
    translated_summary: str = "",
    source_name: str = "Clash Report",
    category: str = "military_conflict",
    event_key: str = "",
    event_entities: list[str] | None = None,
    score: float = 9.0,
    is_breaking: bool = True,
    hours_ago: float = 0.1,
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
        original_summary=summary or f"{title}.",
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
    db = Database(str(tmp_path / "test_regressions.db"))
    await db.connect()
    yield db
    await db.close()


class TestLocalCrossSourceZeroJaccardRegression:
    """Bug 1: Cuba US-strikes story must NEVER be blocked as duplicate of IRGC Baghdad-Basra drone strike."""

    @pytest.mark.asyncio
    async def test_cuba_us_strikes_vs_irgc_baghdad_basra_drone_strike_not_duplicate(self, temp_db):
        now_minus_30m = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        irgc_iraq_history = [
            {
                "id": 701,
                "source_name": "Sabereen News",
                "original_title": "IRGC drone strike targets vehicle on Baghdad-Basra highway",
                "original_summary": (
                    "An Iranian IRGC drone struck a car on the Baghdad-Basra road amid regional tensions "
                    "with the United States, security sources confirmed."
                ),
                "translated_title": "درۆنێکی سوپای پاسداران ئۆتۆمبێلێکی لەسەر ڕێگای بەغدا-بەسرە کردە ئامانج",
                "translated_summary": "فڕۆکەیەکی بێفڕۆکەوانی ئێران هێرشی کردە سەر ئۆتۆمبێلێک لە عێراق.",
                "category": "military_conflict",
                "published_at": now_minus_30m,
                "discovered_at": now_minus_30m,
                "telegram_message_id": 8801,
                "thread_root_message_id": None,
            }
        ]

        # Variant A: Cuba headline with incidental Iran/drone mention in summary
        cuba_art = _make_article(
            title="The United States is stepping up planning for possible military or covert strikes in Cuba",
            url="https://t.me/clashreport/9901",
            summary=(
                "US officials weigh drone and missile strike options in Cuba after recent tensions "
                "involving Iran, senior aides reported."
            ),
        )

        # Variant B: Cuba headline mentioning Iran right in the title (so country guard sees shared Iran)
        cuba_with_iran_title = _make_article(
            title="The United States is stepping up planning for possible military or covert strikes in Cuba amid Iran tensions",
            url="https://t.me/clashreport/9902",
            summary="Officials said covert contingency plans in Cuba are accelerating, separate from drone clashes elsewhere.",
        )

        # Variant C: Pure generic superpower + Iran + strike/drone with zero Jaccard overlap
        generic_no_jaccard_ref = [
            {
                "id": 702,
                "source_name": "SourceA",
                "original_title": "گزارش: درۆنێکی ئێرانی هێرشی کردە سەر ئامانجێک دژی ئەمریکا",
                "original_summary": "هێزەکانی ئێران بە مووشەک و درۆن پێگەیەکیان کردە ئامانج.",
                "category": "military_conflict",
                "published_at": now_minus_30m,
                "discovered_at": now_minus_30m,
                "telegram_message_id": 8802,
                "thread_root_message_id": None,
            }
        ]
        generic_no_jaccard_cand = _make_article(
            title="US officials review covert strike and missile contingencies involving Iran",
            url="https://t.me/clashreport/9903",
            summary="Washington analysts assessed possible military drone scenarios.",
        )

        dedup = SemanticDeduplicator(temp_db)
        assert has_country_mismatch(cuba_art, irgc_iraq_history[0]) is True

        for cand, hist in (
            (cuba_art, irgc_iraq_history),
            (cuba_with_iran_title, irgc_iraq_history),
            (generic_no_jaccard_cand, generic_no_jaccard_ref),
        ):
            res_dup = await dedup.check_duplicate(cand, recent_history=hist)
            res_ev = await dedup.check_event_match(cand, recent_history=hist)
            res_post = await dedup.check_post_translation_duplicate(cand, recent_history=hist)
            for res in (res_dup, res_ev, res_post):
                assert res.is_duplicate is False
                assert res.classification == OUTCOME_NEW_STORY
                assert res.thread_root_message_id is None

        # DuplicateDetector fuzzy check also must not block Cuba vs IRGC Baghdad-Basra
        mock_db = MagicMock()
        mock_db.get_article_by_canonical_url = AsyncMock(return_value=None)
        mock_db.get_recent_content_hashes = AsyncMock(return_value=set())
        mock_db.get_published_event_fingerprints = AsyncMock(return_value=set())
        mock_db.get_recent_normalized_titles = AsyncMock(
            return_value=[(701, "irgc drone strike targets vehicle on baghdad basra highway")]
        )
        dd = DuplicateDetector(mock_db)
        is_dup, _ = await dd.is_duplicate(cuba_art)
        assert is_dup is False
        is_same, _ = await dd.is_same_event_already_published(cuba_art)
        assert is_same is False


class TestThreadGuardNoDuplicateFallthrough:
    """Bug 2: When [THREAD GUARD] blocks a cross-country/generic-only root, article continues as standalone NEW_STORY."""

    @pytest.mark.asyncio
    async def test_classify_matched_event_root_guard_returns_new_story_not_duplicate(self, temp_db):
        now_minus_20m = (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat()
        root_item = {
            "id": 801,
            "source_name": "Reuters",
            "original_title": "Air defense intercepts drone during missile strike and attack alert",
            "original_summary": "Military forces activated air defense systems against incoming drones.",
            "category": "military_conflict",
            "published_at": now_minus_20m,
            "discovered_at": now_minus_20m,
            "telegram_message_id": 5001,
            "thread_root_message_id": None,
        }
        child_item = {
            "id": 802,
            "source_name": "AP",
            "original_title": "Officials report drone alert update at regional base",
            "original_summary": "Officials report drone alert update at regional base.",
            "category": "military_conflict",
            "published_at": now_minus_20m,
            "discovered_at": now_minus_20m,
            "telegram_message_id": 5002,
            "thread_root_message_id": 5001,
        }
        # Exact same phrasing as child_item so _detect_material_delta returns False (previously triggered DUPLICATE fallthrough!)
        cand = _make_article(
            title="Officials report drone alert update at regional base",
            url="https://example.com/distinct-story-standalone",
            summary="Officials report drone alert update at regional base.",
        )

        dedup = SemanticDeduplicator(temp_db)
        res = dedup._classify_matched_event(
            cand,
            child_item,
            [root_item, child_item],
            "local_semantic",
            "Simulated child match",
        )
        assert res.is_duplicate is False
        assert res.classification == OUTCOME_NEW_STORY
        assert res.stage == "country_entity_guard"
        assert res.thread_root_message_id is None
        assert "Duplicate of matched item" not in res.reason

    @pytest.mark.asyncio
    async def test_pipeline_publishes_standalone_when_thread_guard_blocks_root(self, temp_db):
        root_art = _make_article(
            title="Air defense intercepts drone during missile strike and attack alert",
            url="https://reuters.com/world/generic-root-1",
            summary="Military forces activated air defense systems against incoming drones and missiles.",
            hours_ago=0.5,
            status=ArticleStatus.PUBLISHED,
            telegram_message_id=6101,
        )
        root_id = await temp_db.insert_article(root_art)
        await temp_db.update_article_status(
            root_id,
            ArticleStatus.PUBLISHED,
            telegram_message_id=6101,
            published_at=root_art.published_at,
        )

        child_art = _make_article(
            title="US officials review regional security alert update",
            url="https://apnews.com/world/generic-child-2",
            summary="US officials reviewed alert procedures following overnight drone activity.",
            event_key="regional_drone_alert_review",
            event_entities=["drone", "alert", "review", "security"],
            hours_ago=0.3,
            status=ArticleStatus.PUBLISHED,
            telegram_message_id=6102,
            thread_root_message_id=6101,
        )
        child_id = await temp_db.insert_article(child_art)
        await temp_db.update_article_status(
            child_id,
            ArticleStatus.PUBLISHED,
            telegram_message_id=6102,
            thread_root_message_id=6101,
            published_at=child_art.published_at,
        )

        # Candidate has a distinct headline (passes DuplicateDetector) and summary >= 160 chars;
        # matching child_art via event_key forces _classify_matched_event to inspect generic-only
        # root_art, where [THREAD GUARD] blocks the link and MUST let it publish standalone.
        cand = _make_article(
            title="Pentagon expands covert contingency planning over Caribbean tensions",
            url="https://bbc.com/news/standalone-cuba-update",
            summary=(
                "Defense planners updated regional security contingency options for the Caribbean theater "
                "after senior officials reviewed readiness, logistics, and diplomatic fallout across allied commands."
            ),
            source_name="BBC",
            hours_ago=0.05,
            thread_root_message_id=6101,
        )
        cand.is_thread_update = True
        cand.id = await temp_db.insert_article(cand)

        mock_bot = AsyncMock()
        mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=6199))
        mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=6199))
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
                    reason="Distinct security story",
                    passed=True,
                    event_key="regional_drone_alert_review",
                    event_entities=["drone", "alert", "review", "security"],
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
                    "بەرپرسانی ئەمریکا پێداچوونەوە بە ئاگادارکردنەوەیەکی ئەمنیدا دەکەن",
                    "بەرپرسانی ئەمریکا وردەکاریی ڕێکارە ئەمنییەکانیان تاوتوێ کردووە.",
                )
            ),
        ):
            published = await pipeline.process_article(cand)

        assert published is True
        mock_bot.send_message.assert_awaited_once()
        mock_bot.send_photo.assert_not_awaited()
        send_kwargs = mock_bot.send_message.call_args.kwargs
        assert "reply_to_message_id" not in send_kwargs

        saved = await temp_db.get_article_by_canonical_url(cand.canonical_url)
        assert saved is not None
        assert saved.status == ArticleStatus.PUBLISHED
        assert saved.thread_root_message_id is None


class TestBannedTechnologySubstringLeakAndHolidays:
    """Bug 3: Enforce word boundaries against 'ai' substring leaks and allow Iraq/KRG official holidays."""

    def test_dan_goldman_gaza_primary_not_rejected_as_banned_technology(self):
        raw = RawArticle(
            url="https://t.me/clashreport/9950",
            title="Outgoing Rep. Dan Goldman (D-NY) says he lost his June 2026 Democratic primary largely because of Gaza",
            summary=(
                "In a campaign interview, Goldman said backlash against his stance and AIPAC backing "
                "remained the main factor in the Democratic primary loss."
            ),
            source_name="Clash Report",
            category="",
        )
        article = ArticleExtractor().extract(raw)
        assert article.category != "ai_tech"
        assert article.category == "politics_world"

        pre_filter_reason = check_pre_filter_off_topic(article)
        assert pre_filter_reason is None
        is_ok, gate_reason = is_strictly_military_or_political(article)
        assert is_ok is True
        assert "banned_technology" not in gate_reason

        # Verify normalize_category also does not leak 'ai' / 'tech' substrings
        assert normalize_category("campaign") != "ai_tech"
        assert normalize_category("haiti") != "ai_tech"
        assert normalize_category("ai") == "ai_tech"
        assert normalize_category("tech") == "ai_tech"

        # Real consumer tech / AI fluff remains blocked
        tech_raw = RawArticle(
            url="https://example.com/openai-release",
            title="OpenAI releases new AI model update with faster benchmarks",
            summary="Software developers tested the new AI model launch across coding tasks.",
            source_name="TechBlog",
            category="",
        )
        tech_art = ArticleExtractor().extract(tech_raw)
        assert tech_art.category == "ai_tech"
        assert check_pre_filter_off_topic(tech_art) == "banned_technology"

    def test_nvidia_chips_in_iranian_drones_not_rejected_as_banned_technology(self):
        """Military/intelligence/drone/sanctions override prevents defense stories mentioning chips/Nvidia from being rejected."""
        ar_raw = RawArticle(
            url="https://t.me/AjaNews/99881",
            title="العثور على شرائح إنفيديا بمسيرات إيرانية هاجمت قوات أميركية بالشرق الأوسط",
            summary="كشفت مصادر استخباراتية عن العثور على شرائح إلكترونية أمريكية في مسيرات إيرانية.",
            source_name="Al Jazeera",
            category="ai_tech",
        )
        ar_art = ArticleExtractor().extract(ar_raw)
        assert check_pre_filter_off_topic(ar_art) is None
        is_ok, reason = is_strictly_military_or_political(ar_art)
        assert is_ok is True
        assert not reason.startswith("banned_")
        assert "military_intel_override" in reason or "substantive_military" in reason

        # Also bypass when extractor/source tags Nvidia story as `economy_markets` without financial fluff
        ar_art_econ = _make_article(
            title="العثور على شرائح إنفيديا بمسيرات إيرانية هاجمت قوات أميركية بالشرق الأوسط",
            url="https://t.me/AjaNews/99882",
            summary="تقرير يكشف استخدام شرائح إنفيديا في مسيرات هاجمت قوات أميركية.",
            category="economy_markets",
        )
        assert check_pre_filter_off_topic(ar_art_econ) is None

        # English & Sorani variants
        en_art = _make_article(
            title="U.S. Chips Powered Iranian Drones",
            url="https://reuters.com/world/us-chips-iran-drones",
            summary="Intelligence investigators found sanctioned semiconductor chips inside Iranian drones.",
            category="ai_tech",
        )
        assert check_pre_filter_off_topic(en_art) is None

        ckb_art = _make_article(
            title="دۆزینەوەی چیپی تەکنەلۆژیا لەناو درۆنە هێرشبەرەکاندا",
            url="https://rudaw.net/sorani/world/chip-drone",
            summary="دەزگای هەواڵگری دۆزینەوەی چیپی لەناو درۆنەکاندا پشتڕاست کردەوە.",
            category="ai_tech",
        )
        assert check_pre_filter_off_topic(ckb_art) is None

    def test_iraq_krg_official_holiday_prompt_and_prefilter(self):
        for prompt in (GLOBAL_RELEVANCE_SYSTEM_PROMPT, BATCH_RELEVANCE_SYSTEM_PROMPT):
            assert "پشووی فەرمی" in prompt
            assert "تعطيل الدوام الرسمي" in prompt
            assert "score >= 7" in prompt
            assert "KRG" in prompt

        holiday_art = _make_article(
            title="حکوومەتی هەرێمی کوردستان ڕۆژی پێنجشەممە دەکاتە پشووی فەرمی",
            url="https://www.rudaw.net/sorani/kurdistan/holiday-decision-1",
            summary=(
                "ئەنجوومەنی وەزیرانی هەرێمی کوردستان بڕیاریدا ڕۆژی پێنجشەممە لە سەرجەم دامودەزگاکان بکرێتە "
                "پشووی فەرمی و ڕاگەیاندراوێکی فەرمی بۆ هاووڵاتیان بڵاوکردەوە."
            ),
            source_name="Rudaw",
            category="kurdistan",
        )
        assert check_pre_filter_off_topic(holiday_art) is None

        iraq_holiday_art = _make_article(
            title="مجلس الوزراء العراقي يعلن تعطيل الدوام الرسمي يوم الخميس",
            url="https://www.ina.iq/holiday-decision-2",
            summary="أعلن مجلس الوزراء العراقي تعطيل الدوام الرسمي في جميع المؤسسات الحكومية يوم الخميس المقبل.",
            source_name="Al Jazeera",
            category="politics_world",
        )
        assert check_pre_filter_off_topic(iraq_holiday_art) is None
