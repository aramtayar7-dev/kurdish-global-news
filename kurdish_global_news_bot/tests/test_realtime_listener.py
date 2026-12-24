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
    assert "python main.py --realtime --duration 270" in run_step["run"]
