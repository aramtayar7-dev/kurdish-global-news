"""
Regression tests for the 3 production issues observed in GitHub Actions logs:
  1. Updated Gemini model defaults (`gemini-3.8-flash` primary, `gemini-3.5-flash-lite`
     fast fallback, deprecated `gemini-2.5-flash` auto-upgrade) + cleaned OpenRouter `:free`
     defaults and `openrouter/free` JSON extraction hardening.
  2. False-positive Sorani deduplication prevention on leading breaking prefixes (`بەپەلە`,
     `عاجل`, `BREAKING`) and generic news/role stopwords (`بەپەلە`, `نوێنەری`, `سەرۆکی`,
     `وەزیری`, `بەرپرسێک`, `سەرچاوەیەک`, `مراسل`).
  3. Public Telegram web (`t.me/s/<channel>`) direct MP4 video extraction, CDN Referer
     download headers, video-slot backfill when X returns HTTP 429, and FFmpeg/Telegram
     `send_video` pipeline handoff.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import config
from core.balancer import select_paced_batch
from core.importance_ranker import (
    ImportanceRanker,
    RelevanceEvaluation,
    select_top_candidates_for_gemini,
)
from core.pipeline import ArticlePipeline
from monitoring.health import HealthMonitor
from monitoring.metrics import Metrics
from processing.deduplicator import (
    OUTCOME_DUPLICATE,
    OUTCOME_NEW_STORY,
    SemanticDeduplicator,
    strip_breaking_prefix_for_dedup,
)
from processing.extractor import ArticleExtractor
from processing.gemini import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_FALLBACK_MODEL,
    GeminiClient,
    resolve_gemini_model_name,
)
from processing.openrouter_client import OpenRouterClient
from processing.translator import GeminiTranslationProvider, TranslationEngine
from processing.video_processor import _download_video_to_temp, _is_telegram_video_cdn_url
from sources.telegram_source import (
    TelegramSource,
    extract_telegram_video_thumb_url,
    extract_telegram_video_url,
)
from sources.x_video_source import XVideoSource
from storage.database import Database
from storage.models import Article
from tg_bot.publisher import TelegramPublisher


class _AsyncResponseCtx:
    def __init__(self, resp):
        self._resp = resp

    async def __aenter__(self):
        return self._resp

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return False


def _recent_iso(minutes_ago: int = 10) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()


@pytest.fixture
async def temp_db(tmp_path):
    db = Database(str(tmp_path / "test_prod_actions_fixes.db"))
    await db.connect()
    yield db
    await db.close()


# ═══════════════════════════════════════════════════════════════════════════
# 1. Gemini 3.8 Flash Default + 3.5 Flash-Lite Fallback + OpenRouter Hardening
# ═══════════════════════════════════════════════════════════════════════════
class TestGemini38DefaultsAndOpenRouterJson:
    def test_gemini_38_flash_default_and_deprecated_25_auto_upgrade(self):
        assert DEFAULT_GEMINI_MODEL == "gemini-3.8-flash"
        assert GEMINI_FALLBACK_MODEL == "gemini-3.5-flash-lite"
        assert config.GEMINI_MODEL == "gemini-3.8-flash"
        assert "gemini-3.8-flash" in config.GEMINI_SUPPORTED_MODELS
        assert "gemini-3.5-flash-lite" in config.GEMINI_SUPPORTED_MODELS

        # Auto-upgrade legacy/deprecated CI env values so HTTP 404 never recurs
        assert resolve_gemini_model_name("gemini-2.5-flash") == "gemini-3.8-flash"
        assert resolve_gemini_model_name("gemini-2.5-flash-lite") == "gemini-3.5-flash-lite"
        assert resolve_gemini_model_name("") == "gemini-3.8-flash"
        assert resolve_gemini_model_name("gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"

        client = GeminiClient(api_key="test_key")
        assert client.model == "gemini-3.8-flash"
        assert client.fallback_model == "gemini-3.5-flash-lite"

        provider = GeminiTranslationProvider(api_key="test_key")
        assert provider.model == "gemini-3.8-flash"

        engine = TranslationEngine(gemini_api_key="test_key", llm_model="gemini-2.5-flash")
        assert engine.gemini_provider.model == "gemini-3.8-flash"

        ranker = ImportanceRanker(api_key="test_key")
        assert ranker._gemini.model == "gemini-3.8-flash"

    @pytest.mark.asyncio
    async def test_gemini_client_falls_back_to_35_flash_lite_on_http_404(self):
        client = GeminiClient(
            api_key="gem_key_1",
            model="gemini-3.8-flash",
            fallback_model="gemini-3.5-flash-lite",
            base_backoff=0.0,
        )
        called_urls: list[str] = []

        resp_404 = AsyncMock(
            status=404,
            text=AsyncMock(return_value='{"error":{"code":404,"message":"model not found"}}'),
        )
        resp_200 = AsyncMock(
            status=200,
            json=AsyncMock(
                return_value={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": '{"title":"سەردێڕی هەواڵ","summary":"پوختەی هەواڵ بە سۆرانی."}'}
                                ]
                            }
                        }
                    ]
                }
            ),
        )

        def fake_post(url, headers=None, json=None):
            called_urls.append(url)
            if len(called_urls) == 1:
                return _AsyncResponseCtx(resp_404)
            return _AsyncResponseCtx(resp_200)

        mock_session = MagicMock()
        mock_session.closed = False
        mock_session.post = MagicMock(side_effect=fake_post)
        client._session = mock_session

        with patch.object(client, "_get_openrouter_client", return_value=None):
            data = await client.generate_json("Sys", "Usr")

        assert data["title"] == "سەردێڕی هەواڵ"
        assert len(called_urls) == 2
        assert "gemini-3.8-flash:generateContent" in called_urls[0]
        assert "gemini-3.5-flash-lite:generateContent" in called_urls[1]
        # Working fallback model is promoted for remaining requests in the cycle
        assert client.model == "gemini-3.5-flash-lite"

    @pytest.mark.asyncio
    async def test_openrouter_free_json_extraction_handles_null_content_lists_arrays_and_newlines(self):
        # Stale 404 :free models must be absent from defaults while openrouter/free is present
        assert "openrouter/free" in config.OPENROUTER_KURDISH_FREE_MODELS
        assert "deepseek/deepseek-chat-v3-0324:free" not in config.OPENROUTER_KURDISH_FREE_MODELS
        assert "qwen/qwen3-235b-a22b:free" not in config.OPENROUTER_KURDISH_FREE_MODELS

        # 1. Raw unescaped newline inside JSON string + trailing comma + prose braces
        raw_messy = (
            "Sure! Note {schema v1} below:\n```json\n"
            '{"title": "ئەنجوومەنی ئاسایش کۆدەبێتەوە",\n'
            '"summary": "ئەندامانی ئەنجوومەنەکە کۆبوونەوەیان سازکرد.\nبڕیارە تاوتوێی دۆخەکە بکرێت.",}\n'
            "```\nHope this helps!"
        )
        parsed = OpenRouterClient._parse_json_safely(raw_messy)
        assert parsed["title"] == "ئەنجوومەنی ئاسایش کۆدەبێتەوە"
        assert "کۆبوونەوەیان سازکرد" in parsed["summary"]

        # 2. Bare JSON array returned for batch relevance -> wrapped into {"items": [...]}
        batch_arr = OpenRouterClient._parse_json_safely(
            '```json\n[{"idx": 0, "score": 9, "is_breaking": true, "category": "military_conflict"}]\n```'
        )
        assert isinstance(batch_arr.get("items"), list)
        assert batch_arr["items"][0]["score"] == 9

        # 3. `content: null` on attempt 0 (with response_format) -> retries attempt 1 without response_format
        orc = OpenRouterClient(api_key="sk-or-test", models=["openrouter/free"])
        resp_null = AsyncMock(
            status=200,
            json=AsyncMock(return_value={"choices": [{"finish_reason": "stop", "message": {"content": None}}]}),
        )
        resp_parts = AsyncMock(
            status=200,
            json=AsyncMock(
                return_value={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": [
                                    {"type": "text", "text": '{"title": "هەواڵی نوێ", "summary": "وردەکاریی تەواو."}'}
                                ]
                            },
                        }
                    ]
                }
            ),
        )
        calls: list[dict] = []

        def fake_or_post(url, headers=None, json=None, timeout=None):
            calls.append(dict(json))
            return _AsyncResponseCtx(resp_null if len(calls) == 1 else resp_parts)

        mock_sess = MagicMock()
        mock_sess.closed = False
        mock_sess.post = MagicMock(side_effect=fake_or_post)
        orc._session = mock_sess

        res = await orc.generate_json("Sys", "Usr")
        assert res["title"] == "هەواڵی نوێ"
        assert len(calls) == 2
        assert "response_format" in calls[0]
        assert "response_format" not in calls[1]


# ═══════════════════════════════════════════════════════════════════════════
# 2. Sorani Deduplication False-Positive Fix (`بەپەلە`, `نوێنەری`, etc.)
# ═══════════════════════════════════════════════════════════════════════════
class TestSoraniDeduplicationGenericWordFix:
    def test_strip_breaking_prefix_for_dedup_removes_kurdish_arabic_and_english_prefixes(self):
        assert strip_breaking_prefix_for_dedup("🔴 بەپەلە | ترەمپ: من ئەوە دەزانم") == "ترەمپ: من ئەوە دەزانم"
        assert strip_breaking_prefix_for_dedup("بەپەلە | بەپەلە: نوێنەری نەتەوە یەکگرتووەکان") == "نوێنەری نەتەوە یەکگرتووەکان"
        assert strip_breaking_prefix_for_dedup("عاجل | قصف مدفعي في جنوب لبنان") == "قصف مدفعي في جنوب لبنان"
        assert strip_breaking_prefix_for_dedup("BREAKING: Missile strike hits port depot") == "Missile strike hits port depot"

    @pytest.mark.asyncio
    async def test_sorani_dedup_does_not_block_unrelated_breaking_stories_sharing_bapala_or_nwenari(
        self, temp_db
    ):
        dedup = SemanticDeduplicator(temp_db)
        now_iso = _recent_iso(15)

        # Exact published history records from production logs that previously caused false positives
        recent_history = [
            {
                "id": 101,
                "source_name": "Al Jazeera",
                "original_title": "عاجل | ترامب: أنا أعرف ذلك",
                "translated_title": "بەپەلە | ترەمپ: من ئەوە دەزانم",
                "translated_summary": "دۆناڵد ترەمپ سەرۆکی ئەمریکا لە لێدوانێکی کورتدا لە واشنتن وەڵامی ڕۆژنامەنووسانی دایەوە.",
                "published_at": now_iso,
                "telegram_message_id": 5001,
            },
            {
                "id": 102,
                "source_name": "Al Jazeera",
                "original_title": "عاجل | المبعوث الخاص",
                "translated_title": "بەپەلە | نوێنەری بۆ",
                "translated_summary": "نوێنەری تایبەت سەبارەت بە دۆسیەی دیپلۆماسی لێدوانی دا.",
                "published_at": now_iso,
                "telegram_message_id": 5002,
            },
            {
                "id": 103,
                "source_name": "Kurdistan24",
                "original_title": "وەزیری دەرەوە و بەرپرسێک لەسەر سەرچاوەیەک قسەیان کرد",
                "translated_title": "بەپەلە | وەزیری دەرەوە و سەرۆکی شاندەکە گەیشتنە جنێڤ",
                "translated_summary": "بەرپرسێک و سەرچاوەیەک بە پەیامنێری کەناڵەکەیان ڕاگەیاند کۆبوونەوەکە لە سویسرا دەستی پێکرد.",
                "published_at": now_iso,
                "telegram_message_id": 5003,
            },
        ]

        # Candidate A: Unrelated breaking news about UN envoy in Sudan (shares `بەپەلە` and `نوێنەری`)
        cand_sudan = Article(
            id=201,
            original_url="https://t.me/AjaNews/99101",
            canonical_url="https://t.me/AjaNews/99101",
            source_name="Al Jazeera",
            original_title="عاجل | مبعوث الأمم المتحدة يحذر من مجاعة في دارفور بالسودان",
            translated_title="بەپەلە | نوێنەری نەتەوە یەکگرتووەکان هۆشداری لە برسێتی لە دارفۆری سوودان دەدات",
            translated_summary=(
                "نوێنەری نەتەوە یەکگرتووەکان بۆ کاروباری مرۆیی لە سوودان داوای گەیاندنی خۆراک و دەرمانی بۆ کەمپەکانی دارفۆر کرد."
            ),
        )
        res_sudan = await dedup.check_post_translation_duplicate(cand_sudan, recent_history=recent_history)
        assert res_sudan.is_duplicate is False
        assert res_sudan.classification == OUTCOME_NEW_STORY

        # Candidate B: Unrelated breaking news sharing `بەپەلە`, `سەرۆکی`, `وەزیری`, `بەرپرسێک`, `سەرچاوەیەک`
        cand_red_sea = Article(
            id=202,
            original_url="https://t.me/AjaNews/99102",
            canonical_url="https://t.me/AjaNews/99102",
            source_name="Al Jazeera",
            original_title="عاجل | مصدر عسكري: استهداف سفينة شحن في البحر الأحمر قبالة اليمن",
            translated_title="بەپەلە | سەرچاوەیەک و بەرپرسێک: کەشتییەکی بارهەڵگر لە دەریای سوور کرایە ئامانج",
            translated_summary=(
                "بەرپرسێک لە هێزی دەریایی و وەزیری بەرگریی یەمەن باسیان لە هێرشێکی دەریایی نوێ لە نزیک گەرووی بابولمەندەب کرد."
            ),
        )
        res_red_sea = await dedup.check_post_translation_duplicate(cand_red_sea, recent_history=recent_history)
        assert res_red_sea.is_duplicate is False
        assert res_red_sea.classification == OUTCOME_NEW_STORY

        # Positive control: Genuine duplicate Sorani story about the SAME event IS still blocked
        recent_with_erbil = recent_history + [
            {
                "id": 104,
                "source_name": "Kurdistan24",
                "original_title": "هێرشێکی درۆنی بۆ سەر فڕۆکەخانەی هەولێر تێکشکێندرا",
                "translated_title": "بەپەلە | هێرشێکی درۆنی لە نزیک فڕۆکەخانەی نێودەوڵەتیی هەولێر تێکشکێندرا",
                "translated_summary": "سیستەمی بەرگریی ئاسمانی فڕۆکەخانەی نێودەوڵەتیی هەولێر فڕۆکەیەکی بێفڕۆکەوانی بۆمبڕێژکراوی خستە خوارەوە.",
                "published_at": now_iso,
                "telegram_message_id": 5004,
            }
        ]
        cand_erbil_dup = Article(
            id=203,
            original_url="https://t.me/nrttvofficial/88201",
            canonical_url="https://t.me/nrttvofficial/88201",
            source_name="NRT",
            original_title="فڕۆکەیەکی بێفڕۆکەوان لە فڕۆکەخانەی هەولێر خرایە خوارەوە",
            translated_title="فڕۆکەیەکی بێفڕۆکەوانی بۆمبڕێژکراو لە نزیک فڕۆکەخانەی نێودەوڵەتیی هەولێر تێکشکێندرا",
            translated_summary="بەرگریی ئاسمانی لە فڕۆکەخانەی نێودەوڵەتیی هەولێر درۆنێکی خستە خوارەوە و زیانی گیانی نەبوو.",
        )
        res_dup = await dedup.check_post_translation_duplicate(cand_erbil_dup, recent_history=recent_with_erbil)
        assert res_dup.is_duplicate is True
        assert res_dup.classification == OUTCOME_DUPLICATE


# ═══════════════════════════════════════════════════════════════════════════
# 3. Public Telegram Web (`t.me/s/...`) Video Extraction & Pipeline Handoff
# ═══════════════════════════════════════════════════════════════════════════
class TestPublicTelegramVideoIngestionAndPipeline:
    def test_video_rich_telegram_channels_configured_and_x_video_source_preserved(self):
        usernames = {ch["username"].lower() for ch in config.TELEGRAM_SOURCE_CHANNELS}
        assert "clashreport" in usernames
        assert "ajanews" in usernames
        assert "kurdistan24news" in usernames

        # Ensure XVideoSource remains completely intact when cookies/proxy are configured
        x_src = XVideoSource()
        assert x_src.enabled is True
        assert len(config.X_VIDEO_SOURCE_ACCOUNTS) >= 16

    def test_parse_clashreport_public_web_html_extracts_mp4_poster_and_merges_speaker_headline(self):
        fresh_dt = _recent_iso(8)
        html = f"""
        <div class="tgme_widget_message_wrap">
          <div class="tgme_widget_message text_not_supported_wrap js-widget_message" data-post="clashreport/109901">
            <a class="tgme_widget_message_video_player js-message_video_player" href="https://t.me/clashreport/109901">
              <i class="tgme_widget_message_video_thumb" style="background-image:url('https://cdn4.telesco.pe/file/poster_109901.jpg')"></i>
              <div class="tgme_widget_message_video_wrap">
                <video src="//cdn4.telesco.pe/file/airstrike_109901.mp4?token=abc123" class="tgme_widget_message_video"></video>
              </div>
            </a>
            <div class="tgme_widget_message_text">Zelensky:<br/><br/>Russian forces launched 40 cruise missiles targeting energy and defense infrastructure overnight.</div>
            <div class="tgme_widget_message_footer">
              <a class="tgme_widget_message_date" href="https://t.me/clashreport/109901"><time datetime="{fresh_dt}">14:22</time></a>
            </div>
          </div>
        </div>
        """
        src = TelegramSource()
        cfg = next(c for c in config.TELEGRAM_SOURCE_CHANNELS if c["username"].lower() == "clashreport")
        items = src.parse_channel_html(html, cfg)

        assert len(items) == 1
        item = items[0]
        assert item.url == "https://t.me/clashreport/109901"
        assert item.video_url == "https://cdn4.telesco.pe/file/airstrike_109901.mp4?token=abc123"
        assert item.image_url == "https://cdn4.telesco.pe/file/poster_109901.jpg"
        # Speaker prefix "Zelensky:" merged cleanly with sentence so title >= 10 chars & descriptive
        assert item.title.startswith("Zelensky: Russian forces launched 40 cruise missiles")
        assert len(item.title) > 35

    @pytest.mark.asyncio
    async def test_telegram_cdn_video_download_sends_tme_referer_header(self, tmp_path):
        cdn_url = "https://cdn4.telesco.pe/file/breaking_clip.mp4?token=xyz"
        assert _is_telegram_video_cdn_url(cdn_url) is True

        captured_headers: dict[str, str] = {}

        class _FakeContent:
            async def iter_chunked(self, _n):
                yield b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.headers = {"Content-Type": "video/mp4", "Content-Length": "24"}
        mock_resp.content = _FakeContent()

        class _FakeSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def get(self, url, headers=None, allow_redirects=False):
                if headers:
                    captured_headers.update(headers)
                return _AsyncResponseCtx(mock_resp)

        with patch("processing.video_processor.aiohttp.ClientSession", return_value=_FakeSession()):
            dl_path = await _download_video_to_temp(cdn_url, max_bytes=5 * 1024 * 1024, timeout_sec=10.0)

        try:
            assert dl_path is not None and dl_path.exists()
            assert captured_headers.get("Referer") == "https://t.me/"
        finally:
            if dl_path and dl_path.exists():
                dl_path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_telegram_video_backfills_x_429_outage_and_publishes_via_send_video(
        self, temp_db, tmp_path
    ):
        fresh_dt = _recent_iso(6)
        html = f"""
        <div class="tgme_widget_message" data-post="clashreport/109955">
          <a class="tgme_widget_message_video_player" href="https://t.me/clashreport/109955">
            <i class="tgme_widget_message_video_thumb" style="background-image:url('https://cdn4.telesco.pe/file/beirut_thumb.jpg')"></i>
            <div class="tgme_widget_message_video_wrap">
              <video src="https://cdn4.telesco.pe/file/beirut_strike.mp4"></video>
            </div>
          </a>
          <div class="tgme_widget_message_text">Israeli warplanes conduct heavy airstrikes targeting military sites in southern Lebanon border sector.</div>
          <a class="tgme_widget_message_date" href="https://t.me/clashreport/109955"><time datetime="{fresh_dt}">15:00</time></a>
        </div>
        """
        tg_src = TelegramSource()
        clash_cfg = next(c for c in config.TELEGRAM_SOURCE_CHANNELS if c["username"].lower() == "clashreport")
        raw_items = tg_src.parse_channel_html(html, clash_cfg)
        assert len(raw_items) == 1

        tg_vid_article = ArticleExtractor().extract(raw_items[0])
        tg_vid_article.importance_score = 8.6
        tg_vid_article.category = "military_conflict"
        tg_vid_article.region = "middle_east"

        # Simulate X returning 0 videos (HTTP 429) while 5 text-only regional articles compete in batch
        text_articles = [
            Article(
                id=300 + i,
                original_url=f"https://www.aljazeera.com/news/2026/12/10/diplomacy-{i}",
                canonical_url=f"https://www.aljazeera.com/news/2026/12/10/diplomacy-{i}",
                original_title=f"Middle East foreign ministers hold security talks in Doha {i}",
                original_summary="Regional foreign ministers discussed border security and diplomatic de-escalation measures in Doha.",
                source_name="Al Jazeera" if i < 2 else ("Shafaq News" if i < 4 else "Rudaw"),
                category="politics_world",
                region="middle_east",
                importance_score=8.7,
                publication_date=fresh_dt,
            )
            for i in range(5)
        ]

        # 1. Pre-Gemini cap reserves video slot for Telegram video when X bucket is empty
        capped, _ = select_top_candidates_for_gemini(text_articles + [tg_vid_article], max_candidates=5)
        assert any(a.video_url == "https://cdn4.telesco.pe/file/beirut_strike.mp4" for a in capped)

        # 2. Paced 2:2:1 batch selection backfills missing X video slot with the Telegram video
        plan = select_paced_batch(
            text_articles + [tg_vid_article],
            target_posts=5,
            source_mix={"telegram": 2, "x": 2, "search": 1},
        )
        assert any(a.video_url == "https://cdn4.telesco.pe/file/beirut_strike.mp4" for a in plan.selected)

        # 3. Full pipeline + publisher routes `video_url` into FFmpeg branding & `bot.send_video`
        tg_vid_article.id = await temp_db.insert_article(tg_vid_article)
        branded_mp4 = tmp_path / "kgn_branded_clashreport.mp4"
        branded_mp4.write_bytes(b"FAKE_BRANDED_MP4_STREAM")

        mock_bot = AsyncMock()
        mock_bot.send_video = AsyncMock(return_value=MagicMock(message_id=7788))
        mock_bot.send_photo = AsyncMock()

        publisher = TelegramPublisher()
        publisher._channel_id = "@KurdishGlobalNews"
        publisher._bot = mock_bot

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
                    reason="Airstrikes in southern Lebanon",
                    passed=True,
                )
            ),
        ), patch.object(
            pipeline._translator,
            "translate_article",
            new=AsyncMock(
                return_value=(
                    "فڕۆکە جەنگییەکانی ئیسرائیل هێرشی چڕیان کردە سەر باشووری لوبنان",
                    "فڕۆکە جەنگییەکانی ئیسرائیل چەند پێگەیەکی سەربازییان لە ناوچە سنوورییەکانی باشووری لوبنان بۆردومان کرد.",
                )
            ),
        ), patch(
            "tg_bot.publisher.download_and_brand_video",
            new=AsyncMock(return_value=str(branded_mp4)),
        ) as mock_ffmpeg_brand:
            published = await pipeline.process_article(tg_vid_article)

        assert published is True
        mock_ffmpeg_brand.assert_awaited_once_with("https://cdn4.telesco.pe/file/beirut_strike.mp4")
        mock_bot.send_video.assert_awaited_once()
        mock_bot.send_photo.assert_not_awaited()
        caption = mock_bot.send_video.call_args.kwargs["caption"]
        assert "باشووری لوبنان" in caption
