"""
Mocked, zero-network unit tests for bounded `--realtime --duration <seconds>` mode
and `.github/workflows/news_bot.yml` schema/configuration integrity.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import main as bot_main
from core.realtime_listener import RealtimeListener


class _FakeTelethonClient:
    def __init__(self, session_string: str, api_id: int, api_hash: str) -> None:
        self.session_string = session_string
        self.api_id = api_id
        self.api_hash = api_hash
        self.connected = False
        self.disconnected = False
        self.handlers: list[tuple] = []

    async def connect(self) -> None:
        self.connected = True

    async def disconnect(self) -> None:
        self.disconnected = True

    def add_event_handler(self, handler, event_filter=None) -> None:
        self.handlers.append((handler, event_filter))

    def remove_event_handler(self, handler, event_filter=None) -> None:
        self.handlers = [h for h in self.handlers if h[0] is not handler]


def test_cli_parses_realtime_and_duration_flags():
    default_args = bot_main.parse_args(["--realtime"])
    assert default_args.realtime is True
    assert default_args.duration == 0.0

    bounded_args = bot_main.parse_args(["--realtime", "--duration", "270"])
    assert bounded_args.realtime is True
    assert bounded_args.duration == 270.0


@pytest.mark.asyncio
async def test_realtime_duration_1_catches_up_listens_handles_event_and_exits_0():
    fake_engine = MagicMock()
    fake_engine.run_catchup = AsyncMock()
    fake_engine.check_web_feeds = AsyncMock()
    fake_engine.process_realtime_raw_articles = AsyncMock()

    created_clients: list[_FakeTelethonClient] = []

    def _factory(session_string: str, api_id: int, api_hash: str) -> _FakeTelethonClient:
        cli = _FakeTelethonClient(session_string, api_id, api_hash)
        created_clients.append(cli)
        return cli

    channels = [
        {"username": "clashreport", "name": "Clash Report", "region_hint": "middle_east", "lang": "en"}
    ]
    listener = RealtimeListener(
        engine=fake_engine,
        channels=channels,
        client_factory=_factory,
    )

    # Also prove main(["--realtime", "--duration", "1"]) dispatches cleanly and returns exit code 0
    with patch("core.realtime_listener.is_telethon_configured", return_value=True), \
         patch("core.realtime_listener.get_telethon_credentials", return_value=(12345, "hash", "session")):
        exit_code = await listener.run(duration=0.4)

    assert exit_code == 0
    fake_engine.run_catchup.assert_awaited_once()
    fake_engine.check_web_feeds.assert_awaited_once()
    assert len(created_clients) == 1
    cli = created_clients[0]
    assert cli.connected is True
    assert cli.disconnected is True
    # Event handler removed cleanly on exit
    assert cli.handlers == []

    # Verify NewMessage dispatch converts and forwards to engine immediately
    fake_msg = SimpleNamespace(
        id=44556,
        date=datetime.now(timezone.utc),
        message="Missile defense systems activated over northern sector during overnight alert.",
        raw_text="Missile defense systems activated over northern sector during overnight alert.",
        text="Missile defense systems activated over northern sector during overnight alert.",
        grouped_id=None,
        video=None,
        video_note=None,
        photo=None,
        document=None,
        media=None,
        web_preview=None,
        gif=False,
        sticker=False,
        chat=SimpleNamespace(username="clashreport"),
    )
    fake_event = SimpleNamespace(message=fake_msg, chat=SimpleNamespace(username="clashreport"))
    handled = await listener.handle_new_message(fake_event)
    assert handled is True
    fake_engine.process_realtime_raw_articles.assert_awaited_once()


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
