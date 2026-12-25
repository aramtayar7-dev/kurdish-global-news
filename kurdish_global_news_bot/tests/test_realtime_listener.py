"""
Mocked, zero-network unit tests for bounded `--realtime --duration <seconds>` mode:
  - Dialog cache warmup (`get_dialogs(limit=200)`) and matching joined channels by numeric `chat_id`
    even when `username` is absent on the `NewMessage` event.
  - Hybrid 25s fast-poll safety net for unjoined monitored channels (and all channels when joined == 0),
    deduplicated via in-memory `(username, msg_id)` tracking.
  - Clean fast-poll task cancellation on shutdown and FloodWaitError backoff.
  - Catch-up timeout default == 65s.
  - `.github/workflows/news_bot.yml` integrity.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import main as bot_main
from core.realtime_listener import (
    DEFAULT_CATCHUP_TIMEOUT_SECONDS,
    DEFAULT_FAST_POLL_INTERVAL_SECONDS,
    RealtimeListener,
)


def _make_tg_msg(msg_id: int, text: str, username: str | None = None, chat_id: int | None = None) -> SimpleNamespace:
    chat = SimpleNamespace(username=username, id=chat_id) if (username is not None or chat_id is not None) else None
    return SimpleNamespace(
        id=msg_id,
        date=datetime.now(timezone.utc),
        message=text,
        raw_text=text,
        text=text,
        grouped_id=None,
        video=None,
        video_note=None,
        photo=None,
        document=None,
        media=None,
        web_preview=None,
        gif=False,
        sticker=False,
        chat=chat,
        chat_id=chat_id,
    )


class _FakeTelethonClient:
    def __init__(
        self,
        session_string: str,
        api_id: int,
        api_hash: str,
        *,
        dialogs: list | None = None,
        messages_by_channel: dict | None = None,
    ) -> None:
        self.session_string = session_string
        self.api_id = api_id
        self.api_hash = api_hash
        self.connected = False
        self.disconnected = False
        self.dialogs_called_with: list[dict] = []
        self.polled_channels: list[tuple[str, int]] = []
        self.handlers: list[tuple] = []
        self._dialogs = list(dialogs or [])
        self._messages_by_channel = dict(messages_by_channel or {})

    async def connect(self) -> None:
        self.connected = True

    async def disconnect(self) -> None:
        self.disconnected = True

    async def get_dialogs(self, limit: int = 200) -> list:
        self.dialogs_called_with.append({"limit": limit})
        return list(self._dialogs)

    async def get_messages(self, entity: str, limit: int = 2) -> list:
        self.polled_channels.append((entity, limit))
        val = self._messages_by_channel.get(entity.lower(), [])
        if isinstance(val, BaseException):
            raise val
        return list(val)

    def add_event_handler(self, handler, event_filter=None) -> None:
        self.handlers.append((handler, event_filter))

    def remove_event_handler(self, handler, event_filter=None) -> None:
        self.handlers = [h for h in self.handlers if h[0] is not handler]


def test_defaults_and_cli_parsing():
    assert DEFAULT_CATCHUP_TIMEOUT_SECONDS == 65.0
    assert DEFAULT_FAST_POLL_INTERVAL_SECONDS == 25.0

    default_args = bot_main.parse_args(["--realtime"])
    assert default_args.realtime is True
    assert default_args.duration == 0.0

    bounded_args = bot_main.parse_args(["--realtime", "--duration", "270"])
    assert bounded_args.realtime is True
    assert bounded_args.duration == 270.0


@pytest.mark.asyncio
async def test_dialog_cache_and_chat_id_match_without_event_username(caplog):
    fake_engine = MagicMock()
    fake_engine.run_catchup = AsyncMock()
    fake_engine.check_web_feeds = AsyncMock()
    fake_engine.process_realtime_raw_articles = AsyncMock()

    channels = [
        {"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east", "lang": "en"},
        {"username": "unjoined_ch", "name": "Unjoined Ch", "region_hint": "global", "lang": "en"},
    ]
    dialogs = [
        SimpleNamespace(
            id=-1001234567890,
            entity=SimpleNamespace(id=1234567890, username="ClashReport"),
        )
    ]
    created: list[_FakeTelethonClient] = []

    def _factory(session_string: str, api_id: int, api_hash: str) -> _FakeTelethonClient:
        cli = _FakeTelethonClient(session_string, api_id, api_hash, dialogs=dialogs)
        created.append(cli)
        return cli

    listener = RealtimeListener(
        engine=fake_engine,
        channels=channels,
        client_factory=_factory,
        fast_poll_interval=10.0,
    )

    with caplog.at_level(logging.INFO, logger="core.realtime"), \
         patch("core.realtime_listener.is_telethon_configured", return_value=True), \
         patch("core.realtime_listener.get_telethon_credentials", return_value=(12345, "hash", "session")):
        exit_code = await listener.run(duration=0.25)

    assert exit_code == 0
    assert len(created) == 1
    cli = created[0]
    assert cli.dialogs_called_with == [{"limit": 200}]
    assert cli.connected is True and cli.disconnected is True
    assert cli.handlers == []
    assert "[REALTIME] Joined 1/2 monitored channels for instant push." in caplog.text
    assert "[REALTIME] Unjoined channels (1): @unjoined_ch" in caplog.text

    # Unfiltered NewMessage() event (no chats filter)
    assert listener._chat_id_map[-1001234567890]["username"] == "clashreport"
    assert listener._joined_usernames == {"clashreport"}

    # Event with NO username at all, matched purely via numeric chat_id!
    no_username_msg = _make_tg_msg(
        99001,
        "Breaking airstrike reported near northern base with air defense alert.",
        username=None,
        chat_id=-1001234567890,
    )
    event = SimpleNamespace(message=no_username_msg, chat=None, chat_id=-1001234567890)
    with caplog.at_level(logging.INFO, logger="core.realtime"):
        assert await listener.handle_new_message(event) is True
        # Duplicate push event with same (username, msg_id) ignored!
        assert await listener.handle_new_message(event) is False

    assert "[REALTIME] Push event received from @clashreport/99001" in caplog.text
    fake_engine.process_realtime_raw_articles.assert_awaited_once()


@pytest.mark.asyncio
async def test_fast_poll_picks_up_unjoined_channels_dedups_and_cancels_cleanly(caplog):
    fake_engine = MagicMock()
    fake_engine.run_catchup = AsyncMock()
    fake_engine.check_web_feeds = AsyncMock()
    fake_engine.process_realtime_raw_articles = AsyncMock()

    channels = [
        {"username": "joined_ch", "name": "Joined CH", "region_hint": "middle_east", "lang": "en"},
        {"username": "unjoined_ch", "name": "Unjoined CH", "region_hint": "global", "lang": "en"},
    ]
    dialogs = [
        SimpleNamespace(
            id=-100111,
            entity=SimpleNamespace(id=111, username="joined_ch"),
        )
    ]
    already_seen_msg = _make_tg_msg(
        501,
        "Already processed breaking security briefing from joined channel.",
        username="joined_ch",
        chat_id=-100111,
    )
    unjoined_new_msg = _make_tg_msg(
        701,
        "New missile launch detected over regional strait during overnight alert.",
        username="unjoined_ch",
        chat_id=-100222,
    )
    unjoined_dup_msg = _make_tg_msg(
        702,
        "Second message already delivered via push before fast poll ran.",
        username="unjoined_ch",
        chat_id=-100222,
    )
    created: list[_FakeTelethonClient] = []

    def _factory(session_string: str, api_id: int, api_hash: str) -> _FakeTelethonClient:
        cli = _FakeTelethonClient(
            session_string,
            api_id,
            api_hash,
            dialogs=dialogs,
            messages_by_channel={
                "unjoined_ch": [unjoined_new_msg, unjoined_dup_msg],
                "joined_ch": [already_seen_msg],
            },
        )
        created.append(cli)
        return cli

    listener = RealtimeListener(
        engine=fake_engine,
        channels=channels,
        client_factory=_factory,
        fast_poll_interval=0.06,
    )
    # Pre-mark unjoined_ch/702 as already seen via push
    listener._seen_keys.add(("unjoined_ch", 702))

    with caplog.at_level(logging.INFO, logger="core.realtime"), \
         patch("core.realtime_listener.is_telethon_configured", return_value=True), \
         patch("core.realtime_listener.get_telethon_credentials", return_value=(12345, "hash", "session")):
        exit_code = await listener.run(duration=0.22)

    assert exit_code == 0
    cli = created[0]
    assert cli.disconnected is True
    # Only unjoined_ch was polled (with limit=2), NOT joined_ch
    assert cli.polled_channels
    assert all(ch == "unjoined_ch" and lim == 2 for ch, lim in cli.polled_channels)
    # Only msg 701 was dispatched (702 was deduplicated!)
    assert "[REALTIME] Fast-poll discovered @unjoined_ch/701" in caplog.text
    assert "@unjoined_ch/702" not in caplog.text
    assert fake_engine.process_realtime_raw_articles.await_count == 1


@pytest.mark.asyncio
async def test_fast_poll_polls_all_channels_when_none_joined_and_handles_flood_wait(caplog):
    class FloodWaitError(Exception):
        def __init__(self, seconds: int) -> None:
            super().__init__(f"Flood wait {seconds}s")
            self.seconds = seconds

    fake_engine = MagicMock()
    fake_engine.process_realtime_raw_articles = AsyncMock()
    channels = [
        {"username": "ch_a", "name": "Channel A", "region_hint": "middle_east", "lang": "en"},
        {"username": "ch_b", "name": "Channel B", "region_hint": "global", "lang": "en"},
    ]
    cli = _FakeTelethonClient(
        "sess",
        12345,
        "hash",
        dialogs=[],  # 0 joined!
        messages_by_channel={
            "ch_a": FloodWaitError(30),
            "ch_b": [_make_tg_msg(1, "Should not poll after FloodWait")],
        },
    )
    listener = RealtimeListener(engine=fake_engine, channels=channels)
    await listener._populate_dialog_cache(cli)
    assert len(listener._get_fast_poll_channels()) == 2

    with caplog.at_level(logging.WARNING, logger="core.realtime"):
        discovered, flood_s = await listener._fast_poll_once(cli)

    assert discovered == 0
    assert flood_s == 30
    assert "FloodWait (30s)" in caplog.text


def test_main_realtime_cli_exits_with_code_0():
    with patch("main.validate_config", return_value=[]), \
         patch("main.run_realtime", new=AsyncMock(return_value=0)) as mock_rt:
        rc = bot_main.main(["--realtime", "--duration", "1"])
    assert rc == 0
    mock_rt.assert_awaited_once_with(duration=1.0)


@pytest.mark.asyncio
async def test_realtime_exits_cleanly_when_telethon_unconfigured():
    fake_engine = MagicMock()
    fake_engine.run_catchup = AsyncMock()
    fake_engine.check_web_feeds = AsyncMock()

    listener = RealtimeListener(engine=fake_engine, channels=[])
    with patch("core.realtime_listener.is_telethon_configured", return_value=False):
        rc = await listener.run(duration=1.0)

    assert rc == 0
    fake_engine.run_catchup.assert_awaited_once()
    fake_engine.check_web_feeds.assert_awaited_once()


def test_news_bot_workflow_yaml_uses_pip_cache_concurrency_and_bounded_realtime():
    import yaml

    wf_path = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "news_bot.yml"
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))

    assert data["concurrency"]["group"] == "kurdish-global-news-bot"
    assert data["concurrency"]["cancel-in-progress"] is False

    job = data["jobs"]["run-news-bot"]
    assert job["timeout-minutes"] >= 6

    steps = job["steps"]
    setup_py = next(s for s in steps if "setup-python" in str(s.get("uses", "")))
    assert setup_py["with"]["cache"] == "pip"

    run_step = next(s for s in steps if s.get("name") == "Run News Bot Cycle")
    assert "python main.py --realtime --duration 280" in run_step["run"]


def test_tier1_fast_poll_channel_matching_and_intervals():
    import config
    from core.realtime_listener import DEFAULT_TIER1_FAST_POLL_INTERVAL_SECONDS

    assert DEFAULT_TIER1_FAST_POLL_INTERVAL_SECONDS == 12.0
    expected = {
        "sabrennewss",
        "ajanews",
        "alhadath",
        "iranintltv",
        "middle_east_spectator",
        "clashreport",
        "kurdistan24news",
        "rudawarabic",
        "osintdefender",
        "irna_1313",
    }
    configured = {c.lower() for c in config.REALTIME_TIER1_FAST_POLL_CHANNELS}
    assert expected.issubset(configured)

    channels = [
        {"username": "SabrenNewss", "name": "Sabereen", "region_hint": "middle_east", "lang": "ar"},
        {"username": "AlHadath", "name": "Al Hadath", "region_hint": "middle_east", "lang": "ar"},
        {"username": "IRNA_1313", "name": "IRNA", "region_hint": "middle_east", "lang": "fa"},
        {"username": "random_other", "name": "Other", "region_hint": "global", "lang": "en"},
    ]
    listener = RealtimeListener(engine=MagicMock(), channels=channels)
    assert listener._tier1_usernames == {"sabrennewss", "alhadath", "irna_1313"}
    assert listener._get_channel_poll_interval("sabrennewss") == 12.0
    assert listener._get_channel_poll_interval("alhadath") == 12.0
    assert listener._get_channel_poll_interval("irna_1313") == 12.0
    assert listener._get_channel_poll_interval("random_other") == 25.0


@pytest.mark.asyncio
async def test_connect_first_runs_catchup_in_background_without_blocking_push():
    order: list[str] = []
    catchup_started = asyncio.Event()

    async def _slow_catchup():
        order.append("catchup_start")
        catchup_started.set()
        await asyncio.sleep(5.0)
        order.append("catchup_end")

    fake_engine = MagicMock()
    fake_engine.run_catchup = AsyncMock(side_effect=_slow_catchup)
    fake_engine.check_web_feeds = AsyncMock()
    fake_engine.process_realtime_raw_articles = AsyncMock()

    channels = [
        {"username": "AjaNews", "name": "Al Jazeera", "region_hint": "middle_east", "lang": "ar"},
    ]

    class _OrderClient(_FakeTelethonClient):
        async def connect(self) -> None:
            order.append("connect")
            await super().connect()

        def add_event_handler(self, handler, event_filter=None) -> None:
            order.append("add_handler")
            super().add_event_handler(handler, event_filter)

    created: list[_OrderClient] = []

    def _factory(session_string: str, api_id: int, api_hash: str) -> _OrderClient:
        cli = _OrderClient(session_string, api_id, api_hash, dialogs=[])
        created.append(cli)
        return cli

    listener = RealtimeListener(
        engine=fake_engine,
        channels=channels,
        client_factory=_factory,
        fast_poll_interval=10.0,
    )

    t0 = asyncio.get_running_loop().time()
    with patch("core.realtime_listener.is_telethon_configured", return_value=True), \
         patch("core.realtime_listener.get_telethon_credentials", return_value=(12345, "hash", "session")):
        exit_code = await listener.run(duration=0.15)
    elapsed = asyncio.get_running_loop().time() - t0

    assert exit_code == 0
    assert elapsed < 2.0  # Never blocked on 5s catch-up!
    assert order[:3] == ["connect", "add_handler", "catchup_start"]
    assert "catchup_end" not in order
    assert created[0].disconnected is True


@pytest.mark.asyncio
async def test_single_serialized_worker_never_overlaps_two_simultaneous_channels():
    active = 0
    max_active = 0
    processed_sources: list[str] = []

    async def _process(raw_articles):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.04)
        processed_sources.extend(r.source_name for r in raw_articles)
        active -= 1
        return 1

    fake_engine = MagicMock()
    fake_engine.run_catchup = AsyncMock()
    fake_engine.check_web_feeds = AsyncMock()
    fake_engine.process_realtime_raw_articles = AsyncMock(side_effect=_process)

    channels = [
        {"username": "AjaNews", "name": "Al Jazeera", "region_hint": "middle_east", "lang": "ar"},
        {"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east", "lang": "en"},
    ]

    class _PushClient(_FakeTelethonClient):
        def trigger_both(self):
            handler, _ = self.handlers[0]
            ev1 = SimpleNamespace(
                message=_make_tg_msg(101, "Major missile strike reported against northern airbase.", username="AjaNews", chat_id=-1001),
                chat=SimpleNamespace(username="AjaNews", id=-1001),
                chat_id=-1001,
            )
            ev2 = SimpleNamespace(
                message=_make_tg_msg(202, "Major missile strike reported against northern airbase now.", username="clashreport", chat_id=-1002),
                chat=SimpleNamespace(username="clashreport", id=-1002),
                chat_id=-1002,
            )
            asyncio.create_task(handler(ev1))
            asyncio.create_task(handler(ev2))

    created: list[_PushClient] = []

    def _factory(session_string: str, api_id: int, api_hash: str) -> _PushClient:
        cli = _PushClient(session_string, api_id, api_hash, dialogs=[])
        created.append(cli)
        return cli

    listener = RealtimeListener(
        engine=fake_engine,
        channels=channels,
        client_factory=_factory,
        fast_poll_interval=10.0,
    )

    orig_add = _PushClient.add_event_handler

    def _patched_add(self, handler, event_filter=None):
        orig_add(self, handler, event_filter)
        self.trigger_both()

    with patch.object(_PushClient, "add_event_handler", _patched_add), \
         patch("core.realtime_listener.is_telethon_configured", return_value=True), \
         patch("core.realtime_listener.get_telethon_credentials", return_value=(12345, "hash", "session")):
        exit_code = await listener.run(duration=0.2)

    assert exit_code == 0
    assert max_active == 1  # Strictly serialized!
    assert len(processed_sources) == 2


@pytest.mark.asyncio
async def test_call_maybe_async_offloads_sync_io_to_thread():
    import threading
    from core.realtime_listener import _call_maybe_async

    main_tid = threading.get_ident()
    worker_tids: list[int] = []

    def _sync_io(value: str) -> str:
        worker_tids.append(threading.get_ident())
        return f"ok:{value}"

    res = await _call_maybe_async(_sync_io, "payload")
    assert res == "ok:payload"
    assert len(worker_tids) == 1
    assert worker_tids[0] != main_tid


@pytest.mark.asyncio
async def test_single_pass_llm_fast_path_and_skip_pacing():
    from processing.gemini_client import GeminiClient
    from processing.translator import GeminiTranslationProvider

    # 1. Verify skip_pacing=True bypasses _pace_request()
    client = GeminiClient(api_key="fake-key-123", pacing_delay=5.0)
    client._pace_request = AsyncMock()
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.json = AsyncMock(
        return_value={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    '{"score": 9, "is_breaking": true, "category": "military_conflict", '
                                    '"region": "middle_east", "event_key": "erbil_air_defense_intercept", '
                                    '"event_entities": ["erbil", "drone", "air_defense"], '
                                    '"update_type": "new_story", "reason": "Active drone intercept", '
                                    '"title": "بەرگریی ئاسمانی لە هەولێر درۆنێکی خستە خوارەوە", '
                                    '"summary": "سیستەمی بەرگریی ئاسمانی لە هەولێر درۆنێکی نەناسراوی لە ئاسمانی شارەکە خستە خوارەوە. '
                                    'سەرچاوە ئەمنییەکان ڕایانگەیاند کە هیچ زیانێکی گیانی لە ڕووداوەکەدا نەکەوتووەتەوە و لێکۆڵینەوە بەردەوامە.", '
                                    '"why_it_matters": "ئەم ڕووداوە ئاماژەیە بۆ زیادبوونی گرژییە ئەمنییەکان لە باشووری کوردستان."}'
                                )
                            }
                        ]
                    }
                }
            ]
        }
    )
    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_cm.__aexit__ = AsyncMock(return_value=False)
    mock_session = MagicMock()
    mock_session.post = MagicMock(return_value=mock_cm)
    client._get_session = AsyncMock(return_value=mock_session)

    provider = GeminiTranslationProvider(api_key="fake-key-123")
    provider._client = client

    res = await provider.evaluate_and_translate_article(
        title="Air defenses intercept drone over Erbil",
        summary="Security officials said air defense systems shot down an unidentified drone over Erbil with no casualties reported.",
        source_name="Kurdistan24",
        skip_pacing=True,
    )
    assert client._pace_request.await_count == 0
    assert mock_session.post.call_count == 1  # ONE single-pass LLM call!
    assert res["score"] == 9.0
    assert res["is_breaking"] is True
    assert res["category"] == "military_conflict"
    assert res["region"] == "kurdistan_bashur" or res["region"] == "middle_east"
    assert "هەولێر" in res["translated_title"]
    assert res["why_it_matters"]


@pytest.mark.asyncio
async def test_pipeline_process_realtime_article_skips_transient_writes_and_dedups_second_channel():
    from config import ArticleStatus
    from core.pipeline import ArticlePipeline
    from storage.models import Article

    statuses_written: list = []
    published_ids: list[int] = []

    mock_db = MagicMock()

    async def _update_status(article_id, status, **kwargs):
        statuses_written.append((article_id, status))

    mock_db.update_article_status = AsyncMock(side_effect=_update_status)
    mock_db.mark_url_skipped = AsyncMock()
    mock_db.get_recent_published_headlines = AsyncMock(return_value=[])
    mock_db.get_recent_published_articles = AsyncMock(return_value=[])
    mock_db.get_bot_state = AsyncMock(return_value=None)
    mock_db.set_bot_state = AsyncMock()
    mock_db.get_published_event = AsyncMock(return_value=None)
    mock_db.get_published_event_by_canonical_key = AsyncMock(return_value=None)
    mock_db.upsert_published_event = AsyncMock()
    mock_db.record_published_event = AsyncMock()
    mock_db.mark_article_published = AsyncMock()
    mock_db.increment_retry = AsyncMock(return_value=1)
    mock_db.save_event = AsyncMock()
    mock_db.upsert_event = AsyncMock()
    mock_db.insert_event = AsyncMock()
    mock_db.save_published_event = AsyncMock()
    mock_db.record_event = AsyncMock()

    mock_pub = MagicMock()

    async def _pub_article(article, **kwargs):
        published_ids.append(article.id)
        return 700 + article.id

    mock_pub.publish_article = AsyncMock(side_effect=_pub_article)

    mock_health = MagicMock()
    mock_metrics = MagicMock()
    pipeline = ArticlePipeline(
        db=mock_db,
        publisher=mock_pub,
        health=mock_health,
        metrics=mock_metrics,
    )
    pipeline._translator.evaluate_and_translate_article = AsyncMock(
        return_value={
            "score": 9.0,
            "is_breaking": True,
            "category": "military_conflict",
            "region": "middle_east",
            "event_key": "baghdad_base_drone_intercept_dec25",
            "event_entities": ["baghdad", "drone", "intercept", "air_defense"],
            "update_type": "new_story",
            "reason": "Active drone intercept",
            "translated_title": "بەرگریی ئاسمانی لە بەغدا درۆنێکی خستە خوارەوە",
            "translated_summary": (
                "سیستەمی بەرگریی ئاسمانی لە بەغدا درۆنێکی لە ئاسمانی بنکەیەکی سەربازی خستە خوارەوە. "
                "بەرپرسانی ئەمنی ڕایانگەیاند کە ڕووداوەکە هیچ زیانێکی گیانی نەبووە و هێزە ئەمنییەکان لە حاڵەتی ئامادەباشیدان."
            ),
            "why_it_matters": "ئەم ڕووداوە مەترسیی زیادبوونی هێرشەکان لە عێراق پیشان دەدات.",
            "used_fallback": False,
        }
    )
    pipeline._dedup.is_duplicate = AsyncMock(return_value=(False, ""))
    pipeline._dedup.is_same_event_already_published = AsyncMock(return_value=(False, ""))

    now_iso = datetime.now(timezone.utc).isoformat()
    art1 = Article(
        id=1,
        original_title="Air defenses intercept drone over military base in Baghdad",
        original_summary="Security sources confirmed air defenses downed an armed drone near a military base in Baghdad without casualties reported.",
        original_url="https://t.me/AjaNews/9001",
        canonical_url="https://t.me/AjaNews/9001",
        source_name="Al Jazeera",
        publication_date=now_iso,
        discovered_at=now_iso,
        region="middle_east",
    )
    art2 = Article(
        id=2,
        original_title="Air defenses intercept drone over military base in Baghdad",
        original_summary="Security sources confirmed air defenses downed an armed drone near a military base in Baghdad without casualties reported.",
        original_url="https://t.me/clashreport/9002",
        canonical_url="https://t.me/clashreport/9002",
        source_name="Clash Report",
        publication_date=now_iso,
        discovered_at=now_iso,
        region="middle_east",
    )

    shared_history: list[dict] = []
    with patch("tg_bot.admin_control.is_bot_paused", new=AsyncMock(return_value=False)), \
         patch("core.pipeline.AUTO_PUBLISH", True):
        ok1 = await pipeline.process_realtime_article(art1, preloaded_history=shared_history)
        ok2 = await pipeline.process_realtime_article(art2, preloaded_history=shared_history)

    assert ok1 is True
    assert ok2 is False  # Second channel posting the exact same story 1s later blocked!
    assert published_ids == [1]
    # Zero transient VALIDATING / PROCESSING / TRANSLATING DB writes
    transient = {ArticleStatus.VALIDATING, ArticleStatus.PROCESSING, ArticleStatus.TRANSLATING}
    assert all(st not in transient for _, st in statuses_written)
    # Zero 5.0s DB duplicate / same-event / history round-trips!
    mock_db.get_recent_published_headlines.assert_not_awaited()
    pipeline._dedup.is_duplicate.assert_not_awaited()
    pipeline._dedup.is_same_event_already_published.assert_not_awaited()


@pytest.mark.asyncio
async def test_pipeline_process_realtime_respects_tier2_selectivity_gate():
    from core.pipeline import ArticlePipeline
    from storage.models import Article

    mock_db = MagicMock()
    mock_db.update_article_status = AsyncMock()
    mock_db.mark_url_skipped = AsyncMock()
    mock_pub = MagicMock()
    mock_pub.publish_article = AsyncMock()

    pipeline = ArticlePipeline(
        db=mock_db,
        publisher=mock_pub,
        health=MagicMock(),
        metrics=MagicMock(),
    )
    # Score 7.5 global story must be REJECTED by Tier-2 >= 8.5 rule
    pipeline._translator.evaluate_and_translate_article = AsyncMock(
        return_value={
            "score": 7.5,
            "is_breaking": False,
            "category": "politics_world",
            "region": "global",
            "event_key": "sahel_routine_meeting_dec25",
            "event_entities": ["mali", "sahel", "meeting"],
            "update_type": "new_story",
            "reason": "Routine regional speech",
            "translated_title": "کۆبوونەوەیەک لە مالی بەڕێوەچوو",
            "translated_summary": "بەرپرسانی مالی کۆبوونەوەیەکی ڕۆژانەیان سەبارەت بە هاوکارییە ناوچەییەکان لەگەڵ وڵاتانی ساحل ئەنجامدا و بەیاننامەیەکی هاوبەشیان بڵاوکردەوە.",
            "why_it_matters": "",
            "used_fallback": False,
        }
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    art = Article(
        id=9,
        original_title="Mali officials hold routine Sahel regional cooperation meeting",
        original_summary="Officials in Mali met regional counterparts on Friday to discuss routine cooperation frameworks and signed a joint communiqué.",
        original_url="https://t.me/liveuamap/555",
        canonical_url="https://t.me/liveuamap/555",
        source_name="Liveuamap",
        publication_date=now_iso,
        discovered_at=now_iso,
        region="global",
    )

    ok = await pipeline.process_realtime_article(art, preloaded_history=[])
    assert ok is False
    mock_pub.publish_article.assert_not_awaited()
