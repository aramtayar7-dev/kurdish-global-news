"""
Unit tests for `x_video` dedicated source timeout, bounded concurrent batching,
and partial-timeout resilience (preventing `[SOURCE_OUTAGE] x_video` alerts).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import config
from core.engine import NewsEngine
from sources.base import BaseSource, RawArticle
from sources.x_video_source import X_ROTATION_CURSOR_STATE_KEY, XVideoSource
from storage.database import Database
from storage.migrations import run_migrations


def _make_accounts(n: int = 8) -> list[dict[str, Any]]:
    return [
        {
            "handle": f"acct_{i}",
            "display_name": f"Account {i}",
            "region": "middle_east",
            "credibility_tier": 2,
            "is_official_media": True,
        }
        for i in range(n)
    ]


def _make_syndication_entry(acc: dict[str, Any], idx: int) -> dict[str, Any]:
    now = datetime.now(timezone.utc) - timedelta(minutes=5)
    handle = acc["handle"]
    return {
        "handle": handle,
        "status_id": f"9000{idx}",
        "canonical_url": f"https://x.com/{handle}/status/9000{idx}",
        "caption": f"Verified breaking footage from {handle} #{idx}",
        "published_at": now,
        "account": acc,
    }


@pytest.mark.asyncio
async def test_dedicated_x_video_source_timeout_is_honored_over_rss_timeout(monkeypatch):
    # Verify default config values
    assert float(config.X_VIDEO_SOURCE_TIMEOUT_SECONDS) >= 35.0
    assert 6 <= int(config.X_REQUEST_TIMEOUT_S) <= 8

    # Tighten values for fast deterministic test: RSS=0.12s, x_video=1.2s
    monkeypatch.setattr(config, "SOURCE_FETCH_TIMEOUT_SECONDS", 0.12)
    monkeypatch.setattr(config, "X_VIDEO_SOURCE_TIMEOUT_SECONDS", 1.2)

    class _SlowXSource(BaseSource):
        def __init__(self) -> None:
            super().__init__(name="x_video", source_type="x_video", enabled=True)

        async def fetch_articles(self) -> list[RawArticle]:
            await asyncio.sleep(0.25)  # Exceeds 0.12s RSS timeout, well under 1.2s x_video timeout
            return [RawArticle(url="https://x.com/CENTCOM/status/12345", title="Video clip", source_name="CENTCOM")]

    class _SlowRSSSource(BaseSource):
        def __init__(self) -> None:
            super().__init__(name="rss_slow", source_type="rss", enabled=True)

        async def fetch_articles(self) -> list[RawArticle]:
            await asyncio.sleep(0.30)  # Exceeds 0.12s RSS timeout
            return []

    engine = NewsEngine.__new__(NewsEngine)
    engine._source_semaphore = asyncio.Semaphore(5)
    engine._db = MagicMock()
    engine._db.update_source_status = AsyncMock()

    x_src = _SlowXSource()
    rss_src = _SlowRSSSource()
    assert engine._get_source_fetch_timeout(x_src) == pytest.approx(1.2)
    assert engine._get_source_fetch_timeout(rss_src) == pytest.approx(0.12)

    x_items = await engine._fetch_from_source(x_src)
    assert len(x_items) == 1
    engine._db.update_source_status.assert_any_await("x_video", success=True)

    rss_items = await engine._fetch_from_source(rss_src)
    assert rss_items == []
    # RSS timed out at 0.12s
    last_call = engine._db.update_source_status.await_args_list[-1]
    assert last_call.args == ("rss_slow",)
    assert last_call.kwargs["success"] is False
    assert "0.1s" in last_call.kwargs["error"]


@pytest.mark.asyncio
async def test_x_video_concurrent_batch_execution_bounded_by_semaphore_3():
    accounts = _make_accounts(5)
    in_flight = 0
    peak_in_flight = 0

    async def noop_sleep(_s: float) -> None:
        return None

    src = XVideoSource(
        accounts=accounts,
        mirrors=[],
        batch_size=5,
        batch_concurrency=3,
        max_videos_per_cycle=5,
        sleep_fn=noop_sleep,
        rand_uniform_fn=lambda a, b: 0.0,
    )

    async def slow_syndication(acc: dict[str, Any]):
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        await asyncio.sleep(0.18)
        in_flight -= 1
        idx = int(acc["handle"].split("_")[1])
        return [_make_syndication_entry(acc, idx)], True

    src.fetch_channel_syndication = slow_syndication  # type: ignore[method-assign]
    src._resolve_video_metadata = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda h, sid: {
            "video_url": f"https://video.twimg.com/{h}_{sid}.mp4",
            "thumbnail_url": f"https://pbs.twimg.com/{sid}.jpg",
            "duration": 15,
            "width": 720,
            "text": f"Breaking video from {h}",
        }
    )

    t0 = time.monotonic()
    articles = await src.fetch_articles()
    elapsed = time.monotonic() - t0

    assert len(articles) == 5
    # Bounded strictly at 3 concurrent accounts (2 waves of ~0.18s ≈ 0.36s, far faster than 5 * 0.18s = 0.90s)
    assert peak_in_flight == 3
    assert elapsed < 0.75


@pytest.mark.asyncio
async def test_x_video_partial_account_timeouts_return_healthy_videos_and_advance_cursor(
    tmp_path: Path, caplog
):
    db = Database(db_path=tmp_path / "x_partial.db")
    await db.connect()
    await run_migrations(db.conn)

    accounts = _make_accounts(8)

    async def noop_sleep(_s: float) -> None:
        return None

    src = XVideoSource(
        accounts=accounts,
        mirrors=[],
        batch_size=5,
        batch_concurrency=3,
        request_timeout=3,
        max_videos_per_cycle=5,
        sleep_fn=noop_sleep,
        rand_uniform_fn=lambda a, b: 0.0,
        state_store=db,
    )

    async def flaky_syndication(acc: dict[str, Any]):
        handle = acc["handle"]
        idx = int(handle.split("_")[1])
        if idx in (1, 3):
            # Simulate 2 accounts timing out / hanging
            raise asyncio.TimeoutError("simulated per-account timeout")
        return [_make_syndication_entry(acc, idx)], True

    src.fetch_channel_syndication = flaky_syndication  # type: ignore[method-assign]
    src._resolve_video_metadata = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda h, sid: {
            "video_url": f"https://video.twimg.com/{h}_{sid}.mp4",
            "thumbnail_url": f"https://pbs.twimg.com/{sid}.jpg",
            "duration": 20,
            "width": 1280,
            "text": f"Healthy clip from {h}",
        }
    )

    try:
        with caplog.at_level(logging.INFO, logger="sources.x_video_source"):
            articles = await src.fetch_articles()

        # 3 healthy accounts out of 5 MUST still succeed and return videos
        assert len(articles) == 3
        returned_urls = {a.url for a in articles}
        assert "https://x.com/acct_0/status/90000" in returned_urls
        assert "https://x.com/acct_2/status/90002" in returned_urls
        assert "https://x.com/acct_4/status/90004" in returned_urls

        # Rotation cursor advanced safely past the 5-account batch despite 2 timeouts
        assert await db.get_bot_state(X_ROTATION_CURSOR_STATE_KEY) == 5

        # Diagnostic summary logged clearly for GitHub Actions visibility
        diag_logs = [r.getMessage() for r in caplog.records if "X batch diagnostics" in r.getMessage()]
        assert len(diag_logs) == 1
        assert "@acct_1=timeout" in diag_logs[0]
        assert "@acct_3=timeout" in diag_logs[0]
        assert "@acct_0=ok(1)" in diag_logs[0]

        # Running through NewsEngine._fetch_from_source marks x_video healthy (no outage)
        engine = NewsEngine.__new__(NewsEngine)
        engine._source_semaphore = asyncio.Semaphore(5)
        engine._db = MagicMock()
        engine._db.update_source_status = AsyncMock()
        fetched = await engine._fetch_from_source(src)
        assert len(fetched) >= 1
        engine._db.update_source_status.assert_awaited_once_with("x_video", success=True)
    finally:
        await db.close()
