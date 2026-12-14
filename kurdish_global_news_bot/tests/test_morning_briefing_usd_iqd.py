"""
Mocked unit tests (zero network) for Kurdistan/Erbil parallel market USD/IQD rate
extraction from Telegram channel `bazari_dolaraka` in `core/morning_briefing.py`.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import config
from core.morning_briefing import (
    fetch_market_snapshot,
    fetch_usd_iqd_quote,
    format_morning_briefing,
    parse_usd_iqd_100_rate,
)


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


class _FakeResp:
    def __init__(self, status: int, data: dict | None = None, body_text: str = ""):
        self.status = status
        self._data = data
        self._body_text = body_text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def json(self, **_kwargs):
        return self._data

    async def text(self):
        return self._body_text


# ═══════════════════════════════════════════════════════════════════════════
# 1. Parsing Parallel Market `$100` Rates (ASCII + Arabic-Indic / Kurdish Digits)
# ═══════════════════════════════════════════════════════════════════════════
class TestBazariDolarakaRateParsing:
    def test_config_defaults_and_bounds(self):
        assert config.USD_IQD_MARKET_CHANNEL == "bazari_dolaraka"
        assert config.USD_IQD_RATE_MIN_100 == 120_000
        assert config.USD_IQD_RATE_MAX_100 == 300_000

    @pytest.mark.parametrize(
        "post_text,expected",
        [
            ("نرخی دۆلار لە بازاڕی هەولێر: $100 = 168,250", 168_250),
            ("ئێستا لە بازاڕ 100$ = 168,250 دینار", 168_250),
            ("$100=168250", 168_250),
            ("نرخی ئێستا: 100$ = ١٦٨,٢٥٠ دینار", 168_250),
            ("$100 = ١٦٨٬٢٥٠", 168_250),
            ("١٦٨,٢٥٠ = $100", 168_250),
            ("100 دۆلار = 152,750 دینار", 152_750),
        ],
    )
    def test_parses_valid_parallel_market_formats(self, post_text: str, expected: int):
        assert parse_usd_iqd_100_rate(post_text) == expected

    @pytest.mark.parametrize(
        "invalid_post",
        [
            "ڕیکلامی تایبەت: بۆ پەیوەندی 07501682500",
            "بۆ کڕین و فرۆشتن پەیوەندی بکەن بە 07701520000",
            "ئۆفەری نوێ: $100 = 99,000 دینار",          # below 120,000 min
            "خەڵاتی گەورە: $100 = 450,000 دینار",        # above 300,000 max
            "کۆمپانیای بازرگانی داشکاندنی 50% ڕاگەیاند",
            "$100 = 1682500",                             # 7-digit number, not a valid $100 rate
            "",
        ],
    )
    def test_ignores_promos_phone_numbers_and_out_of_range_values(self, invalid_post: str):
        assert parse_usd_iqd_100_rate(invalid_post) is None


# ═══════════════════════════════════════════════════════════════════════════
# 2. Live Fetching (Telethon Primary + Public Web `t.me/s/` Fallback) & Formatting
# ═══════════════════════════════════════════════════════════════════════════
class TestBazariDolarakaFetchingAndFormatting:
    @pytest.mark.asyncio
    async def test_fetches_newest_rate_from_public_web_fallback_and_formats_briefing_line(
        self, monkeypatch
    ):
        monkeypatch.setattr(config, "TG_SESSION_STRING", "")

        # Public Telegram web lists oldest -> newest; newest promo at bottom is ignored,
        # so the latest valid rate (168,250) wins over the older rate (167,500).
        html_page = """
        <div class="tgme_widget_message">
          <div class="tgme_widget_message_text">$100 = 167,500</div>
        </div>
        <div class="tgme_widget_message">
          <div class="tgme_widget_message_text">نرخی ئێستای بازاڕ: 100$ = ١٦٨,٢٥٠</div>
        </div>
        <div class="tgme_widget_message">
          <div class="tgme_widget_message_text">بۆ ڕیکلام پەیوەندی بکەن بە 07501682500</div>
        </div>
        """

        class _WebSession:
            closed = False

            def get(self, url: str, **_kwargs):
                assert "https://t.me/s/bazari_dolaraka" == url
                return _FakeResp(200, body_text=html_page)

        quote = await fetch_usd_iqd_quote(_WebSession(), timeout_sec=5.0)
        assert quote is not None
        assert quote.price == pytest.approx(168_250.0)
        assert quote.label_ku == "دۆلار / دینار (بازاڕ)"
        assert quote.formatted_value == "$100 = 168,250 دینار"
        assert _strip_html(quote.format_line()) == "💵 دۆلار / دینار (بازاڕ): $100 = 168,250 دینار"

    @pytest.mark.asyncio
    async def test_uses_telethon_primary_when_configured_and_skips_promos(self, monkeypatch):
        monkeypatch.setattr(config, "TG_API_ID", 123456)
        monkeypatch.setattr(config, "TG_API_HASH", "deadbeefhash")
        monkeypatch.setattr(config, "TG_SESSION_STRING", "valid_session_string")

        # Telethon returns newest-first
        fake_msgs = [
            SimpleNamespace(id=903, message="ڕیکلامی نوێ بۆ پەیوەندی 07501682500"),
            SimpleNamespace(id=902, message="$100 = 168,250\nبازاڕی دۆلارەکە - هەولێر"),
            SimpleNamespace(id=901, message="$100 = 166,000"),
        ]
        fake_client = MagicMock()
        fake_client.connect = AsyncMock()
        fake_client.disconnect = AsyncMock()
        fake_client.is_user_authorized = AsyncMock(return_value=True)
        fake_client.get_messages = AsyncMock(return_value=fake_msgs)

        web_session = MagicMock()
        web_session.get = MagicMock(side_effect=AssertionError("Should not fall back to web when Telethon succeeds"))

        with patch("sources.telethon_client._build_telethon_client", return_value=fake_client):
            quote = await fetch_usd_iqd_quote(web_session, timeout_sec=5.0)

        assert quote is not None
        assert quote.price == pytest.approx(168_250.0)
        assert _strip_html(quote.format_line()) == "💵 دۆلار / دینار (بازاڕ): $100 = 168,250 دینار"
        fake_client.get_messages.assert_awaited_once_with("bazari_dolaraka", limit=10)
        fake_client.disconnect.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_unreachable_bazari_dolaraka_omits_usd_iqd_without_fake_bank_rate(self, monkeypatch):
        monkeypatch.setattr(config, "TG_SESSION_STRING", "")
        requested_urls: list[str] = []

        class _UnavailableChannelSession:
            closed = False

            def get(self, url: str, **_kwargs):
                requested_urls.append(url)
                if "BZ=F" in url:
                    return _FakeResp(
                        200,
                        {"chart": {"result": [{"meta": {"regularMarketPrice": 83.50, "chartPreviousClose": 82.50}}]}},
                    )
                if "GC=F" in url:
                    return _FakeResp(
                        200,
                        {"chart": {"result": [{"meta": {"regularMarketPrice": 2650.00, "chartPreviousClose": 2640.00}}]}},
                    )
                if "t.me/s/bazari_dolaraka" in url:
                    return _FakeResp(503, body_text="")
                return _FakeResp(404, None)

        snap = await fetch_market_snapshot(timeout_sec=5.0, session=_UnavailableChannelSession())
        assert snap.brent is not None and snap.brent.price == pytest.approx(83.50)
        assert snap.gold is not None and snap.gold.price == pytest.approx(2650.00)
        assert snap.usd_iqd is None

        # Must NEVER query inaccurate international bank forex endpoints (`IQD=X` / `open.er-api.com`)
        assert all("IQD=X" not in u and "open.er-api.com" not in u for u in requested_urls)

        briefing = format_morning_briefing([], snap, date_str="2026-12-14")
        assert "نەوتی برێنت" in briefing.briefing_text
        assert "زێڕ (Gold)" in briefing.briefing_text
        assert "دۆلار / دینار" not in briefing.briefing_text
        assert "151,100" not in briefing.briefing_text
