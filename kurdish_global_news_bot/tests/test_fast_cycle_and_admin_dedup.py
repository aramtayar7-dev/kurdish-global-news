from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import config
from core.engine import NewsEngine
from processing.deduplicator import OUTCOME_DUPLICATE, SemanticDeduplicator
from sources.base import RawArticle
from sources.duckduckgo_source import DuckDuckGoSource
from sources.gdelt_source import GDELTSource
from storage.database import Database
from storage.models import Article
from storage.supabase_db import SupabaseDatabase
from tg_bot.admin_poster import publish_admin_manual_post


@pytest.mark.asyncio
async def test_admin_manual_post_persists_to_db_and_automated_pipeline_skips_duplicate(
    tmp_path: Path,
):
    db = Database(str(tmp_path / "admin_dedup.db"))
    await db.connect()
    try:
        bot = MagicMock()
        bot.defaults = None
        bot.send_photo = AsyncMock(return_value=SimpleNamespace(message_id=8123))
        bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=8124))

        fake_card = tmp_path / "card.jpg"
        fake_card.write_bytes(b"FAKEJPEG")
        card_gen = MagicMock()
        card_gen.generate_card_file = AsyncMock(return_value=fake_card)

        msg = SimpleNamespace(
            message_id=50,
            from_user=SimpleNamespace(id=111222333),
            chat=SimpleNamespace(id=111222333, type="private"),
            text=(
                "فڕۆکەی بێفڕۆکەوان هێرشی کردە سەر فڕۆکەخانەی هەولێر\n"
                "دەنگی چەند تەقینەوەیەک لە نزیک بنکە سەربازییەکە بیسترا."
            ),
            caption=None,
            photo=None,
        )

        pub_res = await publish_admin_manual_post(
            bot,
            msg,
            card_generator=card_gen,
            channel_id="@KurdishGlobalNews",
            admin_chat_id=111222333,
            channel_handle="@KurdishGlobalNews",
            db=db,
        )
        assert pub_res["status"] == "published"

        # 1. Confirm persisted in DB as PUBLISHED with headline + telegram_message_id
        published_history = await db.get_recent_published_headlines(hours=72)
        assert len(published_history) == 1
        row = published_history[0]
        assert row["translated_title"] == "فڕۆکەی بێفڕۆکەوان هێرشی کردە سەر فڕۆکەخانەی هەولێر"
        assert row["telegram_message_id"] == 8123
        assert row["source_name"] == "Admin Manual"

        # 2. Automated pipeline receives same story translated slightly differently -> blocked as duplicate
        dedup = SemanticDeduplicator(db=db)
        incoming_auto = Article(
            id=999,
            canonical_url="https://www.aljazeera.net/news/erbil-drone-attack",
            original_url="https://www.aljazeera.net/news/erbil-drone-attack",
            original_title="مسيّرات تستهدف مطار أربيل الدولي",
            translated_title="فڕۆکەی بێفڕۆکەوان فڕۆکەخانەی هەولێری کردە ئامانج",
            translated_summary="بەپێی سەرچاوەکان دەنگی تەقینەوە لە نزیک فڕۆکەخانەی هەولێر بیسترا.",
            source_name="Al Jazeera",
            category="kurdistan",
            importance_score=9.5,
            is_breaking=True,
        )
        dedup_res = await dedup.check_post_translation_duplicate(
            incoming_auto, recent_history=published_history
        )
        assert dedup_res.is_duplicate is True
        assert dedup_res.classification == OUTCOME_DUPLICATE
        assert dedup_res.stage == "post_translation_admin_dedup"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_supabase_admin_post_insert_uses_published_status_and_batch_url_filter():
    calls: list[tuple[str, str, dict | None, object]] = []

    async def _fake_request(
        method: str,
        table_path: str,
        *,
        params=None,
        json_body=None,
        extra_headers=None,
        allow_conflict: bool = False,
    ):
        calls.append((method, table_path, params, json_body))
        resp = MagicMock()
        resp.status_code = 201 if method == "POST" else 200
        if method == "GET" and table_path == "skipped_urls":
            resp.content = b'[{"url_hash":"' + SupabaseDatabase.compute_url_hash("https://example.com/skip").encode() + b'"}]'
            resp.json = lambda: json.loads(resp.content.decode())
        elif method == "GET" and table_path == "articles":
            resp.content = b'[{"canonical_url":"https://example.com/existing","url_hash":"' + SupabaseDatabase.compute_url_hash("https://example.com/existing").encode() + b'"}]'
            resp.json = lambda: json.loads(resp.content.decode())
        elif method == "POST" and table_path == "articles":
            if isinstance(json_body, list):
                out = [{"id": idx + 10, "canonical_url": item["canonical_url"]} for idx, item in enumerate(json_body)]
                resp.content = json.dumps(out).encode()
                resp.json = lambda: out
            else:
                out = [{"id": 501}]
                resp.content = json.dumps(out).encode()
                resp.json = lambda: out
        else:
            resp.content = b"[]"
            resp.json = lambda: []
        return resp

    supa = SupabaseDatabase(url="https://demo.supabase.co", key="secret")
    supa._request = _fake_request  # type: ignore[method-assign]

    # Verify batch filter handles skipped + existing URLs in only 2 GET calls
    known = await supa.filter_known_canonical_urls([
        "https://example.com/skip",
        "https://example.com/existing",
        "https://example.com/fresh-story",
    ])
    assert known == {"https://example.com/skip", "https://example.com/existing"}
    assert len([c for c in calls if c[0] == "GET"]) == 2

    # Verify bulk insert inserts fresh articles in 1 POST call
    fresh_art = Article(
        canonical_url="https://example.com/fresh-story",
        original_url="https://example.com/fresh-story",
        original_title="Fresh Story Title",
    )
    inserted = await supa.insert_articles_batch([fresh_art])
    assert inserted == [(fresh_art, 10)]
    assert len([c for c in calls if c[0] == "POST"]) == 1

    # Also verify manual admin post via publish_admin_manual_post persists PUBLISHED record to Supabase
    calls.clear()
    bot = MagicMock()
    bot.defaults = None
    bot.send_photo = AsyncMock(return_value=SimpleNamespace(message_id=9555))
    bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=9556))
    card_gen = MagicMock()
    fake_card = Path(__file__).resolve()
    card_gen.generate_card_file = AsyncMock(side_effect=lambda *a, **kw: fake_card)

    # Avoid unlinking the test file in publish_admin_manual_post's finally block: use tmp file
    import tempfile
    tmp_jpg = Path(tempfile.NamedTemporaryFile(suffix=".jpg", delete=False).name)
    tmp_jpg.write_bytes(b"JPG")
    card_gen.generate_card_file = AsyncMock(return_value=tmp_jpg)

    admin_msg = SimpleNamespace(
        message_id=61,
        from_user=SimpleNamespace(id=111222333),
        chat=SimpleNamespace(id=111222333, type="private"),
        text="کۆبوونەوەی ئەنجومەنی وەزیران لە هەولێر بەڕێوەچوو",
        caption=None,
        photo=None,
    )
    res_pub = await publish_admin_manual_post(
        bot,
        admin_msg,
        card_generator=card_gen,
        channel_id="@KurdishGlobalNews",
        admin_chat_id=111222333,
        channel_handle="@KurdishGlobalNews",
        db=supa,
    )
    assert res_pub["status"] == "published"
    post_payloads = [c[3] for c in calls if c[0] == "POST" and c[1] == "articles"]
    assert len(post_payloads) == 1
    assert post_payloads[0]["status"] == "PUBLISHED"
    assert post_payloads[0]["translated_title"] == "کۆبوونەوەی ئەنجومەنی وەزیران لە هەولێر بەڕێوەچوو"
    assert post_payloads[0]["telegram_message_id"] == 9555
    assert post_payloads[0]["published_at"]


@pytest.mark.asyncio
async def test_engine_extract_and_insert_batches_db_calls_on_real_database(tmp_path: Path):
    db = Database(str(tmp_path / "batch_extract.db"))
    await db.connect()
    try:
        # Seed 1 skipped and 1 already-discovered article
        await db.mark_url_skipped("https://aljazeera.com/news/skipped-1", reason="low_score")
        await db.insert_article(
            Article(
                canonical_url="https://aljazeera.com/news/existing-1",
                original_url="https://aljazeera.com/news/existing-1",
                original_title="Existing Headline",
            )
        )

        engine = NewsEngine.__new__(NewsEngine)
        engine._db = db
        from processing.extractor import ArticleExtractor
        from monitoring.metrics import Metrics
        engine._extractor = ArticleExtractor()
        engine._metrics = Metrics()

        raws = [
            RawArticle(url="https://aljazeera.com/news/skipped-1", title="Skipped Story", source_name="Al Jazeera"),
            RawArticle(url="https://aljazeera.com/news/existing-1", title="Existing Story", source_name="Al Jazeera"),
            RawArticle(url="https://aljazeera.com/news/brand-new-1", title="New Story One Title", source_name="Al Jazeera"),
            RawArticle(url="https://aljazeera.com/news/brand-new-1?utm_source=x", title="Duplicate In Batch", source_name="Al Jazeera"),
        ]
        discovered = await engine._extract_and_insert(raws)
        assert len(discovered) == 1
        assert discovered[0].canonical_url == "https://aljazeera.com/news/brand-new-1"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_dead_reuters_rss_disabled_and_gdelt_ddg_abort_fast_on_ratelimit(monkeypatch):
    dead_names = {"Reuters World", "GDELT Events", "Reuters Technology", "Reuters Business", "Reuters Science"}
    for feed in config.RSS_FEEDS:
        if feed["name"] in dead_names:
            assert feed["enabled"] is False

    # GDELT aborts remaining queries immediately after first 429
    gdelt = GDELTSource(request_delay=0.0)
    gdelt_calls: list[str] = []

    async def _mock_gdelt_429(q: str):
        gdelt_calls.append(q)
        gdelt._rate_limited_this_cycle = True
        return []

    monkeypatch.setattr(gdelt, "_search_gdelt", _mock_gdelt_429)
    res_g = await gdelt.fetch_articles()
    assert res_g == []
    assert len(gdelt_calls) == 1

    # DuckDuckGo aborts remaining keywords immediately after 202 ratelimit
    ddg = DuckDuckGoSource(request_delay=0.0)
    ddg_calls: list[str] = []

    async def _mock_ddg_202(kw: str):
        ddg_calls.append(kw)
        ddg._rate_limited_this_cycle = True
        return []

    monkeypatch.setattr(ddg, "_search_news", _mock_ddg_202)
    res_d = await ddg.fetch_articles()
    assert res_d == []
    assert len(ddg_calls) == 1
