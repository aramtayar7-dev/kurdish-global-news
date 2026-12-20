"""
Tests for strict Middle East & Kurdistan Tier-1 priority queueing across:
  1. `is_middle_east_priority` classification (English, Arabic, Sorani Kurdish,
     category check, global powers on ME flashpoints, and Unicode word-boundary
     false-positive guards).
  2. 20-article mixed queue (10 Middle East + 10 higher-scoring non-Middle East):
     both pre-Gemini candidate capping (`select_top_candidates_for_gemini`) and
     publishing batch selection (`select_paced_batch`, `sort_batch_with_breaking_fast_lane`,
     and full `NewsEngine._run_batch_pacing_cycle`).
  3. Multi-cycle preemption: 10 waiting non-Middle East items + 3 newly arrived
     Middle East items -> the 3 new Middle East items always publish strictly first
     (tested in batch pacing, smart pacing, and `trim_queue`).
  4. Normal non-Middle East publishing when 0 Middle East items are waiting.
  5. Preservation of within-tier round-robin diversity, promo filtering,
     deduplication, neutrality sanitization, and video-priority ranking.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import config
from config import ArticleStatus
from core.balancer import (
    QuotaBalancer,
    clear_global_selection_reservations,
    get_article_source_key,
    select_paced_batch,
)
from core.engine import NewsEngine, sort_batch_with_breaking_fast_lane
from core.importance_ranker import (
    RelevanceEvaluation,
    article_selection_sort_key,
    is_middle_east_priority,
    select_top_candidates_for_gemini,
)
from core.pipeline import ArticlePipeline
from monitoring.watchdog import AdminWatchdog
from processing.content_formatter import sanitize_neutral_sorani_text
from processing.deduplicator import deduplicate_in_batch_clusters
from sources.base import RawArticle
from storage.database import Database
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


def _fresh_iso(minutes_ago: float = 2.0) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()


def _make_tg_article(
    idx: int,
    title: str,
    *,
    summary: str = "",
    source_name: str = "Al Jazeera",
    channel: str = "AjaNews",
    category: str = "military_conflict",
    region: str = "",
    score: float = 8.0,
    is_breaking: bool = False,
    priority: str = "HIGH",
    minutes_ago: float = 5.0,
    video_url: str | None = None,
    status: str = ArticleStatus.DISCOVERED,
    translated_title: str = "",
    translated_summary: str = "",
) -> Article:
    url = f"https://t.me/{channel}/{70000 + idx}"
    ts = _fresh_iso(minutes_ago=minutes_ago)
    art = Article(
        id=idx,
        original_url=url,
        canonical_url=url,
        original_title=title,
        normalized_title=Article.normalize_title(title),
        original_summary=summary or (
            f"{title}. Security and diplomatic officials issued verified briefings covering "
            "operational posture, military coordination, and strategic developments today."
        ),
        translated_title=translated_title,
        translated_summary=translated_summary,
        source_name=source_name,
        category=category,
        region=region,
        importance_score=score,
        priority="CRITICAL" if is_breaking else priority,
        is_breaking=is_breaking,
        publication_date=ts,
        discovered_at=ts,
        processed_at=ts if status == ArticleStatus.QUEUED else None,
        status=status,
        video_url=video_url,
    )
    art.compute_content_hash()
    art.compute_event_fingerprint()
    return art


def _build_10_me_articles() -> list[Article]:
    """10 distinct Middle East & Kurdistan articles across 5 ME sources (lower scores 7.6..8.5)."""
    specs = [
        ("Al Jazeera", "AjaNews", "Baghdad air defense intercepts armed drone near Iraqi military base"),
        ("Kurdistan24", "Kurdistan24news", "Erbil and Baghdad hold security coordination talks on Peshmerga lines"),
        ("Rudaw", "RudawArabic", "Sulaymaniyah counterterrorism unit conducts border security operation"),
        ("Clash Report", "clashreport", "Israeli warplanes strike military launch sites in southern Lebanon"),
        ("TRT World", "TRTWorld", "Ankara hosts regional defense ministers over northern Syria border"),
        ("Al Jazeera", "AjaNews", "Gaza ceasefire mediators convene urgent diplomatic round in Doha Qatar"),
        ("Kurdistan24", "Kurdistan24news", "Kirkuk joint command reinforces defense perimeter around oilfields"),
        ("Rudaw", "RudawArabic", "Iranian naval forces stage exercises near the Strait of Hormuz"),
        ("Clash Report", "clashreport", "CENTCOM intercepts Houthi anti-ship missile in the Red Sea near Aden"),
        ("TRT World", "TRTWorld", "Riyadh and Amman defense chiefs review Jordan border radar pact"),
    ]
    return [
        _make_tg_article(
            100 + i,
            title,
            source_name=src,
            channel=ch,
            category="kurdistan" if src in ("Kurdistan24", "Rudaw") and i in (1, 2, 6) else "military_conflict",
            score=7.6 + (i % 5) * 0.2,
            is_breaking=False,
            minutes_ago=15.0 + i,  # Older than non-ME items!
        )
        for i, (src, ch, title) in enumerate(specs)
    ]


def _build_10_non_me_articles() -> list[Article]:
    """10 distinct non-Middle East articles across 5 sources with HIGHER scores (9.5..9.95, breaking)."""
    specs = [
        ("Intel Slava Z", "intelslava", "Ukrainian artillery units clash with advancing troops near Donetsk"),
        ("Liveuamap", "liveuamap", "Chinese naval destroyer fleet stages encirclement exercise around Taiwan"),
        ("Bellum Acta", "BellumActaNews", "Polish parliament ratifies Baltic border fortification defense bill"),
        ("Disclose.tv", "disclosetv", "North Korean army tests hypersonic rocket near Pyongyang coastal range"),
        ("Reuters", "ReutersGlobal", "Norwegian coastguard tracks foreign submarines across Arctic waters"),
        ("Intel Slava Z", "intelslava", "French senate approves overseas armored brigade deployment treaty"),
        ("Liveuamap", "liveuamap", "Japanese cabinet authorizes Okinawa coastal interceptor battery expansion"),
        ("Bellum Acta", "BellumActaNews", "Brazilian defense ministry launches Amazon jungle border surveillance"),
        ("Disclose.tv", "disclosetv", "Indian air force commissions mountain radar command along Ladakh"),
        ("Reuters", "ReutersGlobal", "Australian navy signs Pacific nuclear submarine propulsion agreement"),
    ]
    return [
        _make_tg_article(
            200 + i,
            title,
            source_name=src,
            channel=ch,
            category="military_conflict",
            region="global",
            score=9.5 + i * 0.05,
            is_breaking=True,
            priority="CRITICAL",
            minutes_ago=1.0 + i * 0.1,  # Fresher than ME items!
        )
        for i, (src, ch, title) in enumerate(specs)
    ]


# ═══════════════════════════════════════════════════════════════════════════
# 1. Keyword & Category Classification Tests (EN / AR / Sorani + Boundaries)
# ═══════════════════════════════════════════════════════════════════════════


class TestMiddleEastPriorityClassifier:
    @pytest.mark.parametrize(
        "headline",
        [
            # Kurdistan (4 parts)
            "Kurdistan Region cabinet approves defense coordination framework",
            "Drone intercepted near Erbil international airport",
            "Sulaymaniyah counterterrorism unit secures border crossing",
            "Duhok military command reinforces northern frontier posts",
            "Kirkuk joint security operations room holds emergency session",
            "SDF repels armed incursion in Rojava near Qamishli and Kobani",
            "Security forces conduct operations in Bakur near Diyarbakir and Amed",
            "Clashes reported in Rojhelat near Sanandaj and Mahabad",
            # Middle East countries & flashpoints
            "Baghdad parliament votes on Iraqi defense readiness",
            "Tehran conducts ballistic missile test in central Iran",
            "Israeli IDF strikes military launch infrastructure near Golan",
            "Heavy shelling reported across Gaza and West Bank near Jerusalem",
            "Beirut southern suburbs struck amid Lebanon Hezbollah clashes",
            "Damascus air defenses engage incoming missiles over Syria",
            "Jordan reinforces border radar command outside Amman",
            "Turkey deploys troops along southern border from Ankara command",
            "Saudi Arabia hosts Gulf defense ministers in Riyadh",
            "UAE air defenses activated over Abu Dhabi and Dubai",
            "Qatar mediates ceasefire talks in Doha near Al Udeid",
            "Kuwait and Bahrain review maritime security alerts in Manama",
            "Oman naval patrols escort vessels off Muscat coast",
            "Houthis launch anti-ship drones from Yemen over Red Sea near Aden and Bab al-Mandab",
            "Egypt reinforces Sinai border brigades near the Suez Canal",
            "Naval tensions escalate across the Persian Gulf and Strait of Hormuz",
            "CENTCOM announces joint Middle East air defense interception",
            # Global powers acting in or speaking about Middle East flashpoints
            "US Pentagon orders airstrikes against militia depots in Iraq",
            "Russia warns Israel over repeated airstrikes near Damascus",
            "UN Security Council holds emergency vote on Gaza ceasefire",
            "European Union imposes new defense sanctions targeting Iran",
        ],
    )
    def test_english_middle_east_matches_tier1(self, headline: str):
        art = Article(original_title=headline, category="military_conflict")
        assert is_middle_east_priority(art) is True, f"Expected True for EN: {headline}"

    @pytest.mark.parametrize(
        "headline",
        [
            # Kurdistan (Arabic)
            "إقليم كردستان يعقد اجتماعاً أمنياً عاجلاً في أربيل",
            "قوات البيشمركة تعزز انتشارها في السليمانية ودهوك وكركوك",
            "اشتباكات مسلحة في روجآفا قرب القامشلي وكوباني",
            "تطورات سياسية في باكور وديار بكر وآمد",
            "احتجاجات واسعة في روجهلات وسنندج ومهاباد",
            "اجتماع برلماني للأكراد وللكرد حول الترتيبات الأمنية",
            # Middle East countries & flashpoints (Arabic + proclitics + diacritics)
            "العراق يعزز دفاعاته الجوية في بغداد وللعراق خطة طوارئ",
            "طهران تعلن مناورات صاروخية للحرس الثوري الإيراني في إيران",
            "إسرائيل تشن غارات جوية وتستنفر قواتها في تل أبيب والقدس",
            "قصف عنيف على غَزَّة والضفة الغربية وسط تصعيد في فلسطين",
            "لبنان يشهد تصعيداً عسكرياً في بيروت ومواجهات مع حزب الله",
            "سوريا تفعل الدفاع الجوي فوق دمشق وحلب واللاذقية",
            "الأردن يعقد محادثات أمنية حدودية مع وفد عسكري",
            "تركيا تعلن عملية عسكرية عبر الحدود من أنقرة",
            "السعودية تستضيف قمة دفاعية في الرياض",
            "الإمارات ترفع الجاهزية الدفاعية في أبوظبي ودبي",
            "قطر تستضيف جولة مفاوضات جديدة في الدوحة",
            "الكويت والبحرين تبحثان أمن الخليج العربي",
            "سلطنة عُمَان تراقب الملاحة البحرية قرب مسقط",
            "الحوثيون في اليمن يطلقون صواريخ قرب عَدَن وباب المندب في البحر الأحمر",
            "مصر تشدد الإجراءات الأمنية في سيناء وقناة السويس",
            "تصاعد التوتر العسكري في مضيق هرمز وبيان جديد من سنتكوم حول الشرق الأوسط",
            "بغداد - قصف صاروخي يستهدف قاعدة عسكرية",
            "واشنطن وموسكو تتبادلان التحذيرات بشأن التصعيد في إيران وسوريا",
        ],
    )
    def test_arabic_middle_east_matches_tier1(self, headline: str):
        art = Article(original_title=headline, category="military_conflict")
        assert is_middle_east_priority(art) is True, f"Expected True for AR: {headline}"

    @pytest.mark.parametrize(
        "headline",
        [
            # Kurdistan (Sorani + enclitics)
            "حکوومەتی هەرێمی کوردستان لە هەولێردا کۆبوونەوەی ئەمنی ئەنجامدا",
            "هێزەکانی پێشمەرگە لە سلێمانی و دهۆک و کەرکووک ئامادەباشییان ڕاگەیاند",
            "پێکدادانی سەربازی لە ڕۆژئاوای کوردستان و قامیشلۆ و کۆبانێ ڕوویدا",
            "ئۆپەراسیۆنی سەربازی لە ڕۆژاڤا دەستیپێکرد",
            "پێشهاتی سیاسی لە باکووری کوردستان و ئامەد تۆمارکرا",
            "گرژییەکان لە ڕۆژهەڵاتی کوردستان و سنە و مەهاباد زیاد بوون",
            # Middle East countries & flashpoints (Sorani)
            "لە عێراقدا بەرگری ئاسمانی بەغدا درۆنێکی خستە خوارەوە",
            "تاران ڕایگەیاند سوپای پاسداران لە ئێرانەوە مووشەکی تاقیکردەوە",
            "ئیسرائیل هێرشی ئاسمانی لە کەرتی غەززە و کەناری ڕۆژئاوا و قودس ئەنجامدا",
            "فەلەستین و حەماس ڕاگەیەندراویان بڵاوکردەوە",
            "بۆردومان لە باشووری لوبنان و بەیرووت و بنکەکانی حزبوڵڵا",
            "دیمەشق هۆشداری لە هێرشە ئاسمانییەکانی سەر سووریا دەدات",
            "ئوردن و عەممان ئاستی ئامادەباشی سنوورەکانیان بەرزکردەوە",
            "تورکیا و ئەنقەرە پلانی ئۆپەراسیۆنی سەربازییان تاوتوێ کرد",
            "سعوودیە لە ڕیاز کۆبوونەوەی وەزیرانی بەرگری ڕێکخست",
            "ئیمارات و دوبەی و قەتەر و دەوحە گفتوگۆی ئەمنییان کرد",
            "کووەیت و بەحرەین و عومان هاوئاهەنگی دەریاییان زیاد کرد",
            "حووسییەکان لە یەمەن و عەدەن و بابولمەندەب هێرشیان لە دەریای سوور ئەنجامدا",
            "میسر هێزە سەربازییەکانی لە سینا و کەناڵی سوێس زیاد کرد",
            "ئاڵۆزی سەربازی لە کەنداوی فارس و گەرووی هورمز و ڕاگەیەندراوی سێنتکۆم لە ڕۆژهەڵاتی ناوەڕاست",
            "ئەمریکا و نەتەوە یەکگرتووەکان لەسەر دۆخی عێراق و ئێران کۆبوونەوە",
        ],
    )
    def test_sorani_middle_east_matches_tier1(self, headline: str):
        art = Article(original_title=headline, category="military_conflict")
        assert is_middle_east_priority(art) is True, f"Expected True for CKB: {headline}"

    @pytest.mark.parametrize(
        "headline",
        [
            # English word-boundary false-positive traps
            "Woman elected mayor in Romania after parliamentary vote",
            "Ottoman historical archives digitized in Vienna",
            "Commando brigade completes NATO Arctic drills in Sweden",
            "Joe Biden meets European defense leaders in Warsaw",
            "Cargo laden vessels dock in Hamburg under NATO escort",
            "Piranha river patrol deployed in northern Brazil",
            "Miranda legal precedent reviewed by US Supreme Court",
            "Gazette publishes Brussels defense procurement resolution",
            "New fleet commander named in Tokyo defense briefing",
            "Bahamas and Gulf of Mexico maritime warning issued",
            "Police inspect damaged car tyre outside London station",
            "Alexandria Virginia naval yard hosts defense briefing",
            "Russian missiles strike Ukrainian positions near Kyiv and Donetsk",
            "China conducts large naval drills across the Taiwan Strait",
            # Arabic word-boundary false-positive traps
            "مصرع 10 أشخاص في قصف صاروخي شرق أوكرانيا",
            "مصرف أوروبي يرفع الفائدة وسط أزمة اقتصادية",
            "ارتفاع أسعار المعادن والتعدين في الأسواق العالمية",
            "عدنان يشارك في قمة الدفاع الأوروبية في برلين",
            "بعدنا عن الأزمة الحدودية في شمال أوروبا",
            "نعمان يلتقي وزراء الدفاع في باريس",
            "توقف القطار وسقوط قطرات أمطار غزيرة في لندن",
            "الناتو يفرض عقوبات كرد فعل على هجوم أوكرانيا",
            "توقيع اتفاقية دفاعية لمدة 10 سنة في بروكسل",
            "طيران الناتو ونيران المدفعية في الجبهة الأوكرانية",
            "تركيب منظومات دفاع جوي جديدة في بولندا",
            "مهرجان أدبي وتكريم كتاب في مدريد",
            "عاصفة بحرية قوية تضرب خليج المكسيك",
            "اشتباكات مسلحة في الخرطوم بين قوات سودانية",
            # Sorani word-boundary false-positive traps
            "وڵاتانی ڕۆژئاوا سزای نوێیان خستە سەر ڕووسیا",
            "کۆریای باشوور مانۆڕی سەربازی هاوبەشی ئەنجامدا",
            "کۆریای باکوور مووشەکی بالیستی تاقیکردەوە",
            "ڕۆژهەڵاتی ئەورووپا سیستەمی بەرگری ئاسمانی بەهێز دەکات",
            "ناتۆ هێڵی سووری بۆ جموجۆڵەکانی ڕووسیا دیاریکرد",
            "سیناریۆی شەڕ لە ئۆکرانیا گۆڕانکاری بەسەردا هاتووە",
            "لە تێکهەڵچوونەکانی سۆماڵ لە باشووری ڕۆژئاوا کەسێک کوژرا",
            "پەرلەمانی ئەورووپا بڕیارنامەی بەرگری پەسەند کرد",
        ],
    )
    def test_word_boundaries_prevent_false_positives_en_ar_ckb(self, headline: str):
        art = Article(original_title=headline, category="military_conflict")
        assert is_middle_east_priority(art) is False, f"False positive detected for: {headline}"

    def test_category_check_and_anti_spoofing_guards(self):
        # Verified kurdistan category with generic domestic headline -> True
        kurd_cat = Article(
            original_title="Regional cabinet holds emergency security session",
            category="kurdistan",
        )
        assert is_middle_east_priority(kurd_cat) is True

        # RSS feed default category="kurdistan" on foreign Somalia/Ukraine headline -> False
        somalia_spoof = Article(
            original_title="One killed in Somalia clashes in Baidoa",
            original_summary="Clashes erupted in southern Somalia Southwest State.",
            source_name="Al Jazeera",
            category="kurdistan",
        )
        assert is_middle_east_priority(somalia_spoof) is False

        # Telegram region_hint="middle_east" on global Ukraine dispatch -> False
        tg_hint_spoof = Article(
            original_title="Russian forces shell Ukrainian positions near Kharkiv",
            original_summary="Heavy artillery fire reported across eastern Ukraine.",
            source_name="Clash Report",
            category="military_conflict",
            country="middle_east",
            region="middle_east",
        )
        assert is_middle_east_priority(tg_hint_spoof) is False

        # Outlet brand / agency dateline stripped -> False
        brand_spoof = Article(
            original_title="ERBIL (Kurdistan24) - NATO leaders convene summit in Brussels",
            original_summary="Kurdistan24 report covering European alliance talks.",
            source_name="Kurdistan24",
            category="politics_world",
        )
        assert is_middle_east_priority(brand_spoof) is False


# ═══════════════════════════════════════════════════════════════════════════
# 2. 20-Article Mixed Queue (10 ME + 10 Higher-Scoring Non-ME)
# ═══════════════════════════════════════════════════════════════════════════


class TestTwentyArticleMixedQueueStrictTier1First:
    def setup_method(self):
        clear_global_selection_reservations()

    def test_pre_gemini_candidate_cap_selects_all_10_me_before_any_non_me(self):
        me_items = _build_10_me_articles()
        non_me_items = _build_10_non_me_articles()
        assert all(is_middle_east_priority(a) for a in me_items)
        assert all(not is_middle_east_priority(a) for a in non_me_items)

        # Even though non-ME items have higher scores (9.5..9.95, breaking, fresher):
        mixed = non_me_items + me_items

        # Cap = 10 -> ALL 10 Middle East selected, ZERO non-ME
        sel_10, rej_10 = select_top_candidates_for_gemini(mixed, max_candidates=10)
        assert len(sel_10) == 10
        assert all(is_middle_east_priority(a) for a in sel_10)
        assert len(rej_10) == 10
        assert all(not is_middle_east_priority(a) for a, _ in rej_10)

        # Cap = 14 -> First 10 are ALL 10 Middle East, last 4 are non-ME
        sel_14, rej_14 = select_top_candidates_for_gemini(mixed, max_candidates=14)
        assert len(sel_14) == 14
        assert all(is_middle_east_priority(a) for a in sel_14[:10])
        assert all(not is_middle_east_priority(a) for a in sel_14[10:])
        assert len(rej_14) == 6

        # Cap = 20 -> First 10 are ALL 10 Middle East, next 10 are non-ME
        sel_20, rej_20 = select_top_candidates_for_gemini(mixed, max_candidates=20)
        assert len(sel_20) == 20
        assert rej_20 == []
        assert all(is_middle_east_priority(a) for a in sel_20[:10])
        assert all(not is_middle_east_priority(a) for a in sel_20[10:])

    def test_publishing_selection_publishes_all_10_me_before_any_non_me_with_rr_diversity(self, monkeypatch):
        monkeypatch.setattr(config, "ENABLE_SOURCE_DOMINANCE_CAP", False)
        monkeypatch.setattr(config, "MAX_GLOBAL_POSTS_PER_BATCH", 10)
        monkeypatch.setattr(config, "MAX_GLOBAL_POSTS_PER_DAY", 50)

        me_items = _build_10_me_articles()
        non_me_items = _build_10_non_me_articles()
        mixed = non_me_items + me_items

        # Single 20-slot batch: ALL 10 ME strictly before ANY of the 10 higher-scoring non-ME
        plan_20 = select_paced_batch(mixed, target_posts=20, global_posts_last_24h=0)
        assert len(plan_20.selected) == 20
        assert all(is_middle_east_priority(a) for a in plan_20.selected[:10])
        assert all(not is_middle_east_priority(a) for a in plan_20.selected[10:])

        # Multi-cycle 8-post batches:
        clear_global_selection_reservations()
        cycle1 = select_paced_batch(mixed, target_posts=8, global_posts_last_24h=0)
        assert len(cycle1.selected) == 8
        assert all(is_middle_east_priority(a) for a in cycle1.selected)

        # Round-robin diversity preserved across all 5 ME channels in Cycle 1 (<= 2 per channel)
        c1_sources: dict[str, int] = {}
        for art in cycle1.selected:
            k = get_article_source_key(art)
            c1_sources[k] = c1_sources.get(k, 0) + 1
        assert len(c1_sources) == 5
        assert all(cnt <= 2 for cnt in c1_sources.values())

        # Cycle 2 from deferred pool: remaining 2 ME publish at positions 0 and 1 BEFORE any non-ME!
        clear_global_selection_reservations()
        cycle2 = select_paced_batch(cycle1.deferred, target_posts=8, global_posts_last_24h=0)
        assert len(cycle2.selected) == 8
        assert all(is_middle_east_priority(a) for a in cycle2.selected[:2])
        assert all(not is_middle_east_priority(a) for a in cycle2.selected[2:])

        # Combined published sequence across Cycle 1 + Cycle 2: first 10 are ALL 10 ME items!
        combined_order = cycle1.selected + cycle2.selected
        assert all(is_middle_east_priority(a) for a in combined_order[:10])
        assert all(not is_middle_east_priority(a) for a in combined_order[10:])

    def test_sort_batch_with_breaking_fast_lane_never_promotes_non_me_ahead_of_me(self):
        me_regular = _make_tg_article(
            1,
            "Baghdad and Erbil delegations discuss joint security checkpoints",
            source_name="Kurdistan24",
            channel="Kurdistan24news",
            score=7.8,
            is_breaking=False,
            priority="NORMAL",
        )
        me_breaking = _make_tg_article(
            2,
            "Missile barrage targets military base in northern Iraq",
            source_name="Al Jazeera",
            channel="AjaNews",
            score=9.6,
            is_breaking=True,
            priority="CRITICAL",
        )
        non_me_critical = _make_tg_article(
            3,
            "Russian ballistic missiles strike Kyiv defense infrastructure",
            source_name="Liveuamap",
            channel="liveuamap",
            score=9.95,
            is_breaking=True,
            priority="CRITICAL",
        )
        ordered = sort_batch_with_breaking_fast_lane([non_me_critical, me_regular, me_breaking])
        assert [a.id for a in ordered] == [2, 1, 3]

    def test_tier2_never_jumps_ahead_when_me_comes_from_fewer_sources(self, monkeypatch):
        """Even if 6 ME articles come from only 2 ME sources (exceeding cap=2), Tier 2 cannot jump ahead."""
        monkeypatch.setattr(config, "ENABLE_SOURCE_DOMINANCE_CAP", False)
        monkeypatch.setattr(config, "MAX_POSTS_PER_SOURCE_PER_CYCLE", 2)
        monkeypatch.setattr(config, "MAX_GLOBAL_POSTS_PER_BATCH", 8)
        monkeypatch.setattr(config, "MAX_GLOBAL_POSTS_PER_DAY", 50)

        me_src_a = [
            _make_tg_article(
                10 + i,
                f"Erbil Peshmerga forces inspect northern border sector {i}",
                source_name="Kurdistan24",
                channel="Kurdistan24news",
                score=8.0,
            )
            for i in range(3)
        ]
        me_src_b = [
            _make_tg_article(
                20 + i,
                f"Tehran naval command issues Persian Gulf security warning {i}",
                source_name="Al Jazeera",
                channel="AjaNews",
                score=8.0,
            )
            for i in range(3)
        ]
        non_me = _build_10_non_me_articles()[:5]

        plan = select_paced_batch(non_me + me_src_a + me_src_b, target_posts=8, global_posts_last_24h=0)
        assert len(plan.selected) == 8
        # ALL 6 Middle East articles come strictly first (indices 0..5), only slots 6..7 go to non-ME!
        assert all(is_middle_east_priority(a) for a in plan.selected[:6])
        assert all(not is_middle_east_priority(a) for a in plan.selected[6:])


# ═══════════════════════════════════════════════════════════════════════════
# 3. Multi-Cycle Preemption, Normal Non-ME Publishing & Within-Tier Invariants
# ═══════════════════════════════════════════════════════════════════════════


def _build_mock_pub(tmp_path: Path) -> tuple[TelegramPublisher, list[Article]]:
    counter = {"id": 5000}
    published_articles: list[Article] = []

    pub = TelegramPublisher()
    pub._channel_id = "@KurdishGlobalNews"
    bot = AsyncMock()

    async def _fake_publish_article(art: Article) -> int:
        counter["id"] += 1
        published_articles.append(art)
        return counter["id"]

    pub._bot = bot
    pub.publish_article = AsyncMock(side_effect=_fake_publish_article)
    return pub, published_articles


_SORANI_POOL = [
    ("ئۆپەراسیۆنی سەربازی لە هەولێر و کەرکووک دەستیپێکرد", "هێزە ئەمنییەکان پلانی بەرگری سنووریان لە هەرێمی کوردستان پەسەند کرد."),
    ("بەرگری ئاسمانی عێراق درۆنێکی لە نزیک بەغدا خستە خوارەوە", "فەرماندەیی ئۆپەراسیۆنە هاوبەشەکان پشتڕاستی کردەوە هێرشەکە پووچەڵ کرایەوە."),
    ("هێرشی ئاسمانی بنکە سەربازییەکانی باشووری لوبنانی کردە ئامانج", "سەرچاوە مەیدانییەکان ئاماژە بە تەقینەوە و پێکدادانی سەربازی لە سنوور دەکەن."),
    ("دیمەشق ئامادەباشی بەرگری ئاسمانی لە سووریا ڕاگەیاند", "وەزارەتی بەرگری لە دیمەشق ڕایگەیاند چەند ئامانجێکی ئاسمانی تێکشکێنران."),
    ("ئەنقەرە میوانداری کۆبوونەوەی وەزیرانی بەرگری ناوچەکە دەکات", "گفتوگۆی ئەمنی و سنووری نێوان وەزیرانی بەرگری لە ئەنقەرە بەڕێوەچوو."),
    ("ناوەندگیرانی ئاگربەستی غەززە لە دەوحە کۆبوونەوە", "شاندە دیپلۆماسییەکان لە قەتەر پێشنیازی نوێی ئاگربەستیان تاوتوێ کرد."),
    ("تاران مانۆڕی دەریایی لە نزیک گەرووی هورمز ئەنجامدا", "هێزی دەریایی ئێران ڕایگەیاند یەکە سەربازییەکان لە کەنداو جێگیر کراون."),
    ("سێنتکۆم مووشەکێکی دژەکەشتی لە دەریای سوور پووچەڵ کردەوە", "فەرماندەیی ناوەندی ئەمریکا بڵاویکردەوە هێرشێک لە نزیک عەدەن ڕێگری لێکرا."),
    ("ڕیاز و عەممان ڕێککەوتنی چاودێری ڕاداری سنووریان نوێکردەوە", "وەزارەتی بەرگری سعوودیە و ئوردن هاوئاهەنگی ئەمنییان فراوانتر کرد."),
    ("سلێمانی پلانی هاوئاهەنگی سنووری ڕاگەیاند", "بەرپرسانی ئەمنی لە سلێمانی ڕێوشوێنی نوێی پاراستنی سنووریان گرتەبەر."),
    ("تۆپخانەی ئۆکرانیا لە سنووری دۆنێتسک پێکدادانی توندی ئەنجامدا", "یەکە سەربازییەکان بڵاویانکردەوە شەڕی قورس لە بەرەکانی ڕۆژهەڵات بەردەوامە."),
    ("کەشتییە جەنگییەکانی چین مانۆڕی دەریاییان لە دەوروبەری تایوان دەستپێکرد", "وەزارەتی بەرگری تایوان چاودێری جووڵەی کەشتییەکان لە ئاوەکان دەکات."),
    ("پەرلەمانی پۆڵەندا یاسای قایمکردنی سنووری باڵتیکی پەسەند کرد", "حکوومەتی وارشۆ بودجەی نوێی بۆ دروستکردنی بەربەستی سنووری تەرخان کرد."),
    ("پیۆنگیانگ تاقیکردنەوەی ڕۆکێتی خێرایی بەرزی لە کەناراو ئەنجامدا", "سەرچاوە سەربازییەکان ڕایانگەیاند تاقیکردنەوەکە لە بنکەیەکی کەناراوی کراوە."),
    ("کەشتییەکانی نەرویج ژێردەریایی بیانیان لە جەمسەری باکوور چاودێری کرد", "پاسەوانی کەناراوی ئۆسلۆ ڕاپۆرتی چاودێری ئاوە ساردەکانی بڵاوکردەوە."),
    ("ئەنجومەنی پیرانی فەڕەنسا پەیماننامەی ناردنی لیوای زرێپۆشی پەسەند کرد", "پاریس ڕێککەوتنی نوێی هاوکاری سەربازی دەرەکی خستە بواری جێبەجێکردنەوە."),
    ("کابینەی ژاپۆن پاتری بەرگری کەناراوەکانی ئۆکیناوای فراوانتر کرد", "تۆکیۆ سیستەمی نوێی چاودێری دوورگەکانی باشووری دامەزراند."),
    ("وەزارەتی بەرگری بەرازیل چاودێری سنووری دارستانی ئەمازۆنی دەستپێکرد", "یەکە هاوبەشەکان فڕۆکەی بێفڕۆکەوان بۆ پاراستنی سنوورەکان بەکاردەهێنن."),
    ("هێزی ئاسمانی هیندستان ناوەندی چاودێری شاخاوی لە لاداخ کردەوە", "دەلهی ئامێری نوێی چاودێری سنووری لە ناوچە بەرزەکان جێگیر کرد."),
    ("هێزی دەریایی ئوسترالیا گرێبەستی ژێردەریایی ئەتۆمی لە زەریای هێمن واژۆ کرد", "کانبێرا قۆناغی یەکەمی پڕۆژەی کەشتیسازی ستراتیژی ڕاگەیاند."),
]


class TestMultiCyclePreemptionAndNormalGlobalPublishing:
    def setup_method(self):
        clear_global_selection_reservations()

    @pytest.mark.asyncio
    async def test_multi_cycle_preemption_3_new_me_preempt_10_waiting_non_me_batch_engine(
        self, tmp_path, monkeypatch
    ):
        """
        10 non-ME items (high scores 9.5..9.95, breaking) are already QUEUED and waiting.
        In the next cycle, 3 NEW Middle East items (lower scores 8.0..8.2, non-breaking) arrive.
        Verify all 3 new Middle East items are published FIRST (positions 0, 1, 2) strictly
        before any waiting non-Middle East item!
        """
        monkeypatch.setattr(config, "ENABLE_BATCH_PACING_ENGINE", True)
        monkeypatch.setattr(config, "BATCH_TARGET_POSTS", 5)
        monkeypatch.setattr(config, "BATCH_PUBLISH_INTERVAL_SECONDS", 0.0)
        monkeypatch.setattr(config, "BATCH_REST_COOLDOWN_MINUTES", 0.0)
        monkeypatch.setattr(config, "BATCH_ALIGN_TO_MINUTE_BOUNDARY", False)
        monkeypatch.setattr(config, "ENABLE_SOURCE_DOMINANCE_CAP", False)
        monkeypatch.setattr(config, "MAX_GLOBAL_POSTS_PER_BATCH", 1)
        monkeypatch.setattr(config, "MAX_GLOBAL_POSTS_PER_DAY", 25)

        db = Database(str(tmp_path / "preempt_batch.db"))
        await db.connect()
        try:
            # Seed 20 published ME posts so 90/10 ratio allows non-ME posts to be eligible too
            now_iso = _fresh_iso(minutes_ago=30.0)
            for j in range(20):
                seed_me = _make_tg_article(
                    900 + j,
                    f"Prior Iraq security patrol update {j}",
                    source_name="Al Jazeera",
                    channel="AjaNews",
                    region="middle_east",
                    status=ArticleStatus.PUBLISHED,
                    translated_title=f"هەواڵی پێشووی عێراق ژمارە {j}",
                    translated_summary="بەیاننامەی ئەمنی عێراق.",
                )
                sid = await db.insert_article(seed_me)
                await db.update_article_status(
                    sid, ArticleStatus.PUBLISHED, published_at=now_iso, telegram_message_id=9000 + j
                )

            distinct_non_me_keys = [
                ("donetsk_artillery_clash", ["donetsk", "ukraine", "artillery"]),
                ("taiwan_naval_encirclement", ["taiwan", "china", "destroyers"]),
                ("poland_baltic_fortification", ["poland", "baltic", "parliament"]),
                ("pyongyang_hypersonic_range", ["pyongyang", "hypersonic", "rocket"]),
                ("norway_arctic_submarines", ["norway", "arctic", "coastguard"]),
                ("france_armored_brigade_pact", ["france", "senate", "armored"]),
                ("okinawa_coastal_interceptors", ["japan", "okinawa", "battery"]),
                ("brazil_amazon_surveillance", ["brazil", "amazon", "jungle"]),
                ("india_ladakh_mountain_radar", ["india", "ladakh", "mountain"]),
                ("australia_pacific_submarines", ["australia", "pacific", "propulsion"]),
            ]

            # Seed 10 waiting QUEUED non-Middle East items with HIGHER scores (9.5..9.95, breaking)
            waiting_non_me = _build_10_non_me_articles()
            for idx, art in enumerate(waiting_non_me):
                st, ss = _SORANI_POOL[10 + idx]
                ek, ee = distinct_non_me_keys[idx]
                art.status = ArticleStatus.QUEUED
                art.translated_title = st
                art.translated_summary = ss
                art.processed_at = _fresh_iso(minutes_ago=20.0)
                art.event_key = ek
                art.event_entities = ee
                aid = await db.insert_article(art)
                await db.update_article_status(
                    aid,
                    ArticleStatus.QUEUED,
                    translated_title=st,
                    translated_summary=ss,
                    importance_score=art.importance_score,
                    priority=art.priority,
                    is_breaking=True,
                    region="global",
                    event_key=ek,
                    event_entities=ee,
                )

            # Next cycle arrives with 3 NEW Middle East articles (lower scores 8.0..8.2, non-breaking)
            new_me_specs = [
                ("Al Jazeera", "AjaNews", "Baghdad air defense intercepts hostile drone near Taji camp", "taji_camp_drone_intercept", ["baghdad", "taji", "drone"]),
                ("Kurdistan24", "Kurdistan24news", "Erbil Peshmerga command announces new border security patrol", "erbil_peshmerga_border_patrol", ["erbil", "peshmerga", "border"]),
                ("Clash Report", "clashreport", "Israeli jets strike military radar depot in southern Lebanon", "south_lebanon_radar_strike", ["israel", "lebanon", "airstrike"]),
            ]
            raw_new_me = [
                RawArticle(
                    url=f"https://t.me/{ch}/{81000 + i}",
                    title=title,
                    summary=(
                        f"{title}. Military spokespeople issued official operational details "
                        "confirming defensive deployments and regional coordination."
                    ),
                    source_name=src,
                    category="military_conflict",
                    publication_date=_fresh_iso(minutes_ago=1.0),
                )
                for i, (src, ch, title, _ek, _ee) in enumerate(new_me_specs)
            ]

            pub, published_articles = _build_mock_pub(tmp_path)
            engine = NewsEngine()
            engine._db = db
            engine._publisher = pub
            engine._watchdog = AdminWatchdog(db=db, publisher=pub)
            engine._watchdog._enabled = False
            engine._pipeline = ArticlePipeline(db=db, publisher=pub, health=engine._health, metrics=engine._metrics)
            engine._pipeline._extractor.fetch_article_content_and_image = AsyncMock(return_value=("", None))
            key_map = {t: (ek, ee) for _s, _c, t, ek, ee in new_me_specs}
            engine._pipeline._ranker.evaluate_batch_relevance = AsyncMock(
                side_effect=lambda arts, **kw: [
                    RelevanceEvaluation(
                        score=8,
                        is_breaking=False,
                        category="kurdistan" if "Erbil" in a.original_title else "military_conflict",
                        reason="Verified ME military news",
                        passed=True,
                        event_key=key_map[a.original_title][0],
                        event_entities=key_map[a.original_title][1],
                    )
                    for a in arts
                ]
            )
            tr_idx = {"i": 0}

            async def _fake_tr(title: str, summary: str = "", **_kw):
                i = tr_idx["i"]
                tr_idx["i"] += 1
                return _SORANI_POOL[i % 10]

            engine._pipeline._translator.translate_article = AsyncMock(side_effect=_fake_tr)

            res = await engine._run_batch_pacing_cycle(raw_new_me, recent_history=[])
            # 3 new ME items + 1 eligible waiting non-ME item (under hard 1-global-per-batch guard) = 4
            assert res["published"] == 4
            assert len(published_articles) == 4

            # ALL 3 newly arrived Middle East items MUST publish FIRST (indices 0, 1, 2)!
            assert all(is_middle_east_priority(a) for a in published_articles[:3])
            # Only AFTER all 3 ME items does a waiting non-ME item publish at index 3!
            assert not is_middle_east_priority(published_articles[3])
            # Remaining 9 non-ME items remain cleanly QUEUED for future cycles
            remaining_q = await db.get_queued_articles()
            assert len(remaining_q) == 9
            assert all(not is_middle_east_priority(a) for a in remaining_q)
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_multi_cycle_preemption_in_smart_pacing_and_queue_trim(self, tmp_path, monkeypatch):
        """
        Verify multi-cycle preemption also works in legacy Smart Pacing mode AND that
        `trim_queue` retains Tier-1 ME items ahead of higher-scoring Tier-2 non-ME items.
        """
        monkeypatch.setattr(config, "ENABLE_BATCH_PACING_ENGINE", False)
        monkeypatch.setattr(config, "ENABLE_SMART_PACING", True)
        monkeypatch.setattr(config, "MAX_NORMAL_POSTS_PER_CYCLE", 3)
        monkeypatch.setattr(config, "INTRA_CYCLE_POST_DELAY_SECONDS", 0.0)
        monkeypatch.setattr(config, "MIN_MINUTES_BETWEEN_NORMAL_POSTS", 0.0)
        monkeypatch.setattr(config, "ENABLE_SOURCE_DOMINANCE_CAP", False)

        db = Database(str(tmp_path / "preempt_smart.db"))
        await db.connect()
        try:
            # 1) Verify trim_queue retains ME items over higher-scoring non-ME items
            waiting_non_me = _build_10_non_me_articles()
            for idx, art in enumerate(waiting_non_me):
                st, ss = _SORANI_POOL[10 + idx]
                art.status = ArticleStatus.QUEUED
                art.translated_title = st
                art.translated_summary = ss
                art.is_breaking = False  # Normal waiting non-ME with high score 9.5..9.95
                art.priority = "HIGH"
                art.processed_at = _fresh_iso(minutes_ago=15.0)
                aid = await db.insert_article(art)
                await db.update_article_status(
                    aid,
                    ArticleStatus.QUEUED,
                    translated_title=st,
                    translated_summary=ss,
                    importance_score=art.importance_score,
                    priority="HIGH",
                    is_breaking=False,
                    region="global",
                )

            # Insert 3 ME items (score 8.0) and trim to max_size=10 -> all 3 ME survive!
            me_3 = _build_10_me_articles()[:3]
            for idx, art in enumerate(me_3):
                st, ss = _SORANI_POOL[idx]
                art.status = ArticleStatus.QUEUED
                art.translated_title = st
                art.translated_summary = ss
                art.processed_at = _fresh_iso(minutes_ago=2.0)
                aid = await db.insert_article(art)
                await db.update_article_status(
                    aid,
                    ArticleStatus.QUEUED,
                    translated_title=st,
                    translated_summary=ss,
                    importance_score=8.0,
                    priority="NORMAL",
                    is_breaking=False,
                )

            trimmed = await db.trim_queue(max_size=10)
            assert trimmed == 3
            surviving = await db.get_queued_articles()
            assert len(surviving) == 10
            assert sum(1 for a in surviving if is_middle_east_priority(a)) == 3
            assert all(is_middle_east_priority(a) for a in surviving[:3])

            # 2) Run Smart Pacing cycle (limit=3): all 3 ME publish FIRST, 0 non-ME publish!
            pub, published_articles = _build_mock_pub(tmp_path)
            engine = NewsEngine()
            engine._db = db
            engine._publisher = pub
            engine._pipeline = ArticlePipeline(db=db, publisher=pub, health=engine._health, metrics=engine._metrics)
            engine._pipeline._extractor.fetch_article_content_and_image = AsyncMock(return_value=("", None))

            res = await engine._run_smart_pacing_cycle([], recent_history=[])
            assert res["published"] == 3
            assert len(published_articles) == 3
            assert all(is_middle_east_priority(a) for a in published_articles)
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_no_middle_east_waiting_non_me_publishes_normally(self, tmp_path, monkeypatch):
        """When 0 Middle East items are waiting, non-Middle East items select and publish normally."""
        monkeypatch.setattr(config, "ENABLE_SOURCE_DOMINANCE_CAP", False)
        monkeypatch.setattr(config, "MAX_GLOBAL_POSTS_PER_BATCH", 8)
        monkeypatch.setattr(config, "MAX_GLOBAL_POSTS_PER_DAY", 50)
        monkeypatch.setattr(config, "BATCH_TARGET_POSTS", 5)
        monkeypatch.setattr(config, "BATCH_PUBLISH_INTERVAL_SECONDS", 0.0)
        monkeypatch.setattr(config, "BATCH_REST_COOLDOWN_MINUTES", 0.0)
        monkeypatch.setattr(config, "BATCH_ALIGN_TO_MINUTE_BOUNDARY", False)

        non_me = _build_10_non_me_articles()
        assert all(not is_middle_east_priority(a) for a in non_me)

        # 1) Pre-Gemini cap selects top non-ME candidates normally
        capped, rejected = select_top_candidates_for_gemini(non_me, max_candidates=6)
        assert len(capped) == 6
        assert len(rejected) == 4

        # 2) select_paced_batch selects non-ME normally with round-robin diversity
        clear_global_selection_reservations()
        plan = select_paced_batch(non_me, target_posts=5, global_posts_last_24h=0)
        assert len(plan.selected) == 5

        # 3) QuotaBalancer.select_batch selects non-ME normally
        bal_plan = QuotaBalancer(batch_limit=8).select_batch(non_me, limit=5)
        assert len(bal_plan.selected) == 5

        # 4) Full NewsEngine batch pacing cycle publishes queued non-ME normally when 0 ME exist
        db = Database(str(tmp_path / "non_me_only.db"))
        await db.connect()
        try:
            now_iso = _fresh_iso(minutes_ago=30.0)
            for j in range(60):
                seed_me = _make_tg_article(
                    950 + j,
                    f"Prior Baghdad security update {j}",
                    region="middle_east",
                    status=ArticleStatus.PUBLISHED,
                    translated_title=f"هەواڵی پێشووی بەغدا {j}",
                    translated_summary="بەیاننامەی ئەمنی.",
                )
                sid = await db.insert_article(seed_me)
                await db.update_article_status(
                    sid, ArticleStatus.PUBLISHED, published_at=now_iso, telegram_message_id=9500 + j
                )

            for idx, art in enumerate(non_me[:5]):
                st, ss = _SORANI_POOL[10 + idx]
                art.status = ArticleStatus.QUEUED
                art.translated_title = st
                art.translated_summary = ss
                art.processed_at = _fresh_iso(minutes_ago=10.0)
                aid = await db.insert_article(art)
                await db.update_article_status(
                    aid,
                    ArticleStatus.QUEUED,
                    translated_title=st,
                    translated_summary=ss,
                    importance_score=art.importance_score,
                    priority=art.priority,
                    is_breaking=True,
                    region="global",
                )

            pub, published_articles = _build_mock_pub(tmp_path)
            engine = NewsEngine()
            engine._db = db
            engine._publisher = pub
            engine._watchdog = AdminWatchdog(db=db, publisher=pub)
            engine._watchdog._enabled = False
            engine._pipeline = ArticlePipeline(db=db, publisher=pub, health=engine._health, metrics=engine._metrics)
            engine._pipeline._extractor.fetch_article_content_and_image = AsyncMock(return_value=("", None))

            monkeypatch.setattr(config, "MAX_GLOBAL_POSTS_PER_BATCH", 1)
            res1 = await engine._run_batch_pacing_cycle([], recent_history=[])
            assert res1["published"] == 1
            res2 = await engine._run_batch_pacing_cycle([], recent_history=[])
            assert res2["published"] == 1
            assert len(published_articles) == 2
            assert all(not is_middle_east_priority(a) for a in published_articles)
            assert len({a.canonical_url for a in published_articles}) == 2
        finally:
            await db.close()

    def test_existing_promo_dedup_neutrality_and_video_priority_intact_within_tier(self, monkeypatch):
        monkeypatch.setattr(config, "ENABLE_SOURCE_DOMINANCE_CAP", False)

        # 1) Promo filter still rejects promotional post even if it mentions Erbil/Baghdad
        promo_me = _make_tg_article(
            1,
            "Watch our full episode on YouTube discussing Erbil and Baghdad politics! Subscribe to our channel.",
            summary="Join us live on YouTube and support us on Patreon for Erbil analysis.",
            source_name="Clash Report",
            channel="clashreport",
        )
        real_me = _make_tg_article(
            2,
            "Iraqi defense command intercepts armed drone near Baghdad military base",
            source_name="Al Jazeera",
            channel="AjaNews",
        )
        sel, rej = select_top_candidates_for_gemini([promo_me, real_me], max_candidates=5)
        assert [a.id for a in sel] == [2]
        assert len(rej) == 1 and rej[0][0].id == 1

        # 2) Video-priority ranking intact within Tier 1, while non-ME video NEVER beats Tier 1 ME text
        me_text = _make_tg_article(
            3,
            "Damascus air defense engages targets over southern Syria",
            source_name="Al Jazeera",
            channel="AjaNews",
            score=8.5,
            video_url=None,
        )
        me_sabereen_video = _make_tg_article(
            4,
            "Video shows missile interception over Baghdad air defense sector",
            source_name="Sabereen News",
            channel="SabrenNewss",
            score=8.0,
            video_url="telethon://SabrenNewss/70004",
        )
        non_me_video = _make_tg_article(
            5,
            "Video shows Ukrainian air defense intercepting drones over Kyiv",
            source_name="Sabereen News",
            channel="SabrenNewss",
            score=9.8,
            is_breaking=True,
            video_url="telethon://SabrenNewss/70005",
        )
        assert article_selection_sort_key(me_sabereen_video) < article_selection_sort_key(me_text)
        assert article_selection_sort_key(me_text) < article_selection_sort_key(non_me_video)

        plan = select_paced_batch([non_me_video, me_text, me_sabereen_video], target_posts=2, global_posts_last_24h=0)
        assert [a.id for a in plan.selected] == [4, 3]

        # 3) In-batch deduplication collapses duplicate ME reports cleanly
        dup_a = _make_tg_article(
            11,
            "Ballistic missile strike hits Ein al-Asad military base in Anbar Iraq",
            summary="Security sources confirmed four rockets struck Ein al-Asad airbase in Anbar Iraq.",
            source_name="Al Jazeera",
            channel="AjaNews",
        )
        dup_b = _make_tg_article(
            12,
            "Four rockets target Ein al-Asad military airbase in Anbar Iraq",
            summary="Iraqi security officials reported ballistic missile impacts at Ein al-Asad airbase in Anbar.",
            source_name="Clash Report",
            channel="clashreport",
        )
        winners, dropped = deduplicate_in_batch_clusters([dup_a, dup_b])
        assert len(winners) == 1
        assert len(dropped) == 1

        # 4) Neutrality sanitization stays intact
        neutralized = sanitize_neutral_sorani_text("هێزەکانی قەوارەی زایۆنی هێرشیان کردە سەر باشووری لوبنان")
        assert "زایۆنی" not in neutralized
