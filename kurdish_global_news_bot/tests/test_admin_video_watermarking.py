"""
Mocked unit tests (zero network) for:
  1. `processing.video_processor.resolve_ffmpeg_binary()` falling back cleanly to
     `imageio_ffmpeg.get_ffmpeg_exe()` when `shutil.which("ffmpeg")` returns `None`.
  2. Manual admin video posting (`tg_bot/admin_poster.py`, `api/webhook.py`, `admin_webhook.py`)
     downloading into `/tmp`, applying the top-right KGN logo watermark (`-preset ultrafast -crf 26 -c:a copy`),
     uploading the watermarked `.mp4` via `send_video`, cleaning up `/tmp` in `finally:`,
     and falling back gracefully to original `file_id` on oversized videos or watermark errors/timeouts.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import config
from api.webhook import process_webhook_payload
from processing.video_processor import apply_brand_watermark, resolve_ffmpeg_binary
from tg_bot.admin_poster import publish_admin_manual_post


# ═══════════════════════════════════════════════════════════════════════════
# 1. `imageio-ffmpeg` Fallback When System `ffmpeg` Is Absent (Vercel Runtime)
# ═══════════════════════════════════════════════════════════════════════════
class TestImageioFfmpegFallback:
    def test_dependencies_declare_imageio_ffmpeg(self):
        root = config.ASSETS_DIR.parent
        req_txt = (root / "requirements.txt").read_text(encoding="utf-8")
        pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
        assert "imageio-ffmpeg" in req_txt
        assert "imageio-ffmpeg" in pyproject
        assert config.ADMIN_VIDEO_WATERMARK_MAX_MB == 20

    def test_resolve_ffmpeg_binary_prefers_system_and_falls_back_to_imageio_ffmpeg(self, monkeypatch):
        fake_mod = ModuleType("imageio_ffmpeg")
        fake_mod.get_ffmpeg_exe = lambda: "/var/task/imageio_ffmpeg/binaries/ffmpeg-linux64"  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake_mod)

        # System PATH takes precedence when present
        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"):
            assert resolve_ffmpeg_binary() == "/usr/bin/ffmpeg"

        # Falls back to imageio_ffmpeg.get_ffmpeg_exe() when system ffmpeg is missing (Vercel)
        with patch("processing.video_processor.shutil.which", return_value=None):
            assert resolve_ffmpeg_binary() == "/var/task/imageio_ffmpeg/binaries/ffmpeg-linux64"

    @pytest.mark.asyncio
    async def test_apply_brand_watermark_uses_imageio_ffmpeg_when_which_is_none(self, monkeypatch, tmp_path):
        fake_mod = ModuleType("imageio_ffmpeg")
        fake_mod.get_ffmpeg_exe = lambda: "/opt/static/ffmpeg-static"  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake_mod)
        monkeypatch.setattr(config, "BRAND_VIDEO_WATERMARK", True)

        raw_mp4 = tmp_path / "clip.mp4"
        raw_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42rawvideo")

        captured_cmds: list[list[str]] = []

        async def _fake_exec(*cmd, **kwargs):
            captured_cmds.append(list(cmd))
            Path(cmd[-1]).write_bytes(b"\x00\x00\x00\x18ftypmp42watermarked")
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        with patch("processing.video_processor.shutil.which", return_value=None), patch(
            "processing.video_processor.asyncio.create_subprocess_exec", side_effect=_fake_exec
        ):
            out_str, was_branded = await apply_brand_watermark(
                raw_mp4,
                timeout_sec=25.0,
                output_dir=tmp_path,
            )

        assert was_branded is True
        assert len(captured_cmds) == 1
        assert captured_cmds[0][0] == "/opt/static/ffmpeg-static"
        assert "-preset" in captured_cmds[0] and "ultrafast" in captured_cmds[0]
        assert "-crf" in captured_cmds[0] and "26" in captured_cmds[0]
        assert Path(out_str).parent == tmp_path
        Path(out_str).unlink(missing_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# 2. Manual Admin Video Watermarking in `/tmp` + Safe Fallbacks
# ═══════════════════════════════════════════════════════════════════════════
def _make_admin_bot(video_bytes: bytes = b"\x00\x00\x00\x18ftypmp42adminclip", tg_file_size: int | None = None):
    bot = MagicMock()
    bot.defaults = None
    bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=77))
    bot.send_photo = AsyncMock(return_value=SimpleNamespace(message_id=78))

    uploaded_payloads: list[object] = []

    async def _fake_send_video(**kwargs):
        vid = kwargs.get("video")
        if hasattr(vid, "read"):
            uploaded_payloads.append(("file_bytes", vid.read()))
        else:
            uploaded_payloads.append(("file_id", vid))
        return SimpleNamespace(message_id=8801)

    bot.send_video = AsyncMock(side_effect=_fake_send_video)
    bot._uploaded_payloads = uploaded_payloads

    tg_file = MagicMock()
    tg_file.file_size = tg_file_size if tg_file_size is not None else len(video_bytes)
    tg_file.download_as_bytearray = AsyncMock(return_value=bytearray(video_bytes))
    bot.get_file = AsyncMock(return_value=tg_file)
    return bot


def _make_admin_video_msg(
    *,
    file_id: str = "BAACAgIAAxk_ADMIN_VID_1",
    file_size: int = 4 * 1024 * 1024,
    caption: str = "بەپەلە | دیمەنی ڕاستەوخۆ لە هەولێرەوە\nوردەکاری زیاتر بڵاوکرایەوە.",
):
    return SimpleNamespace(
        message_id=501,
        from_user=SimpleNamespace(id=111222333),
        chat=SimpleNamespace(id=111222333, type="private"),
        text=None,
        caption=caption,
        photo=None,
        video=SimpleNamespace(file_id=file_id, file_size=file_size),
        animation=None,
        document=None,
    )


class TestAdminVideoWatermarking:
    @pytest.mark.asyncio
    async def test_admin_video_downloads_to_tmp_watermarks_uploads_and_cleans_up(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(config, "BRAND_VIDEO_WATERMARK", True)
        monkeypatch.setattr(config, "ADMIN_VIDEO_WATERMARK_MAX_MB", 20)

        bot = _make_admin_bot(video_bytes=b"\x00\x00\x00\x18ftypmp42raw_admin_video")
        msg = _make_admin_video_msg(file_size=5 * 1024 * 1024)

        created_work_dirs: list[Path] = []
        orig_tempdir = tempfile.TemporaryDirectory

        def _spy_tempdir(*args, **kwargs):
            td = orig_tempdir(prefix=kwargs.get("prefix", "kgn_admin_vid_"), dir=str(tmp_path))
            created_work_dirs.append(Path(td.name))
            return td

        wm_bytes = b"\x00\x00\x00\x18ftypmp42watermarked_kgn_admin_video"
        ffmpeg_cmds: list[list[str]] = []

        async def _fake_ffmpeg(*cmd, **kwargs):
            ffmpeg_cmds.append(list(cmd))
            Path(cmd[-1]).write_bytes(wm_bytes)
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        with patch("tg_bot.admin_poster.tempfile.TemporaryDirectory", side_effect=_spy_tempdir), patch(
            "processing.video_processor.shutil.which", return_value=None
        ), patch(
            "processing.video_processor._resolve_imageio_ffmpeg_exe", return_value="/opt/ffmpeg"
        ), patch(
            "processing.video_processor.asyncio.create_subprocess_exec", side_effect=_fake_ffmpeg
        ):
            result = await publish_admin_manual_post(
                bot,
                msg,
                channel_id="@KurdishGlobalNews",
                admin_chat_id=111222333,
                channel_handle="@KurdishGlobalNews",
            )

        assert result["status"] == "published"
        assert result["used_video"] is True
        assert result["video_watermarked"] is True
        bot.get_file.assert_awaited_once_with("BAACAgIAAxk_ADMIN_VID_1")
        bot.send_video.assert_awaited_once()
        # Uploaded the watermarked MP4 bytes (NOT raw file_id!)
        assert bot._uploaded_payloads == [("file_bytes", wm_bytes)]
        assert len(ffmpeg_cmds) == 1
        assert ffmpeg_cmds[0][0] == "/opt/ffmpeg"
        assert "-preset" in ffmpeg_cmds[0] and "ultrafast" in ffmpeg_cmds[0]
        assert "-crf" in ffmpeg_cmds[0] and "26" in ffmpeg_cmds[0]
        # Temporary directory inside tmp MUST be cleaned up in finally
        assert len(created_work_dirs) == 1
        assert not created_work_dirs[0].exists()

    @pytest.mark.asyncio
    async def test_oversized_admin_video_logs_warning_and_falls_back_to_file_id(
        self, monkeypatch, caplog
    ):
        monkeypatch.setattr(config, "BRAND_VIDEO_WATERMARK", True)
        monkeypatch.setattr(config, "ADMIN_VIDEO_WATERMARK_MAX_MB", 20)

        bot = _make_admin_bot()
        msg = _make_admin_video_msg(
            file_id="BAACAgIAAxk_BIG_25MB",
            file_size=25 * 1024 * 1024,  # 25 MB > 20 MB serverless cap
        )

        with caplog.at_level(logging.WARNING, logger="tg_bot.admin_poster"):
            result = await publish_admin_manual_post(
                bot,
                msg,
                channel_id="@KurdishGlobalNews",
                admin_chat_id=111222333,
                channel_handle="@KurdishGlobalNews",
            )

        assert result["status"] == "published"
        assert result["used_video"] is True
        assert result["video_watermarked"] is False
        bot.get_file.assert_not_awaited()
        assert bot._uploaded_payloads == [("file_id", "BAACAgIAAxk_BIG_25MB")]
        assert any("ADMIN_VIDEO_WATERMARK_MAX_MB" in rec.message for rec in caplog.records)

    @pytest.mark.asyncio
    async def test_watermark_error_or_timeout_logs_warning_cleans_tmp_and_falls_back_to_file_id(
        self, monkeypatch, tmp_path, caplog
    ):
        monkeypatch.setattr(config, "BRAND_VIDEO_WATERMARK", True)
        monkeypatch.setattr(config, "ADMIN_VIDEO_WATERMARK_MAX_MB", 20)

        bot = _make_admin_bot()
        msg = _make_admin_video_msg(file_id="BAACAgIAAxk_FAIL_FALLBACK", file_size=3 * 1024 * 1024)

        created_work_dirs: list[Path] = []
        orig_tempdir = tempfile.TemporaryDirectory

        def _spy_tempdir(*args, **kwargs):
            td = orig_tempdir(prefix=kwargs.get("prefix", "kgn_admin_vid_"), dir=str(tmp_path))
            created_work_dirs.append(Path(td.name))
            return td

        with caplog.at_level(logging.WARNING, logger="tg_bot.admin_poster"), patch(
            "tg_bot.admin_poster.tempfile.TemporaryDirectory", side_effect=_spy_tempdir
        ), patch(
            "processing.video_processor.apply_brand_watermark",
            new=AsyncMock(side_effect=asyncio.TimeoutError()),
        ):
            result = await publish_admin_manual_post(
                bot,
                msg,
                channel_id="@KurdishGlobalNews",
                admin_chat_id=111222333,
                channel_handle="@KurdishGlobalNews",
            )

        assert result["status"] == "published"
        assert result["used_video"] is True
        assert result["video_watermarked"] is False
        assert bot._uploaded_payloads == [("file_id", "BAACAgIAAxk_FAIL_FALLBACK")]
        assert any("timed out" in rec.message for rec in caplog.records)
        assert len(created_work_dirs) == 1
        assert not created_work_dirs[0].exists()

    @pytest.mark.asyncio
    async def test_vercel_webhook_end_to_end_watermarks_admin_video(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "BRAND_VIDEO_WATERMARK", True)
        monkeypatch.setattr(config, "ADMIN_VIDEO_WATERMARK_MAX_MB", 20)

        bot = _make_admin_bot(video_bytes=b"\x00\x00\x00\x18ftypmp42vercel_raw")
        wm_bytes = b"\x00\x00\x00\x18ftypmp42vercel_branded"

        async def _fake_ffmpeg(*cmd, **kwargs):
            Path(cmd[-1]).write_bytes(wm_bytes)
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        payload = {
            "update_id": 991001,
            "message": {
                "message_id": 610,
                "date": 1734000000,
                "chat": {"id": 111222333, "type": "private"},
                "from": {"id": 111222333, "is_bot": False, "first_name": "Admin"},
                "caption": "کۆبوونەوەی بەپەلەی ئەمنی لە هەولێر دەستی پێ کرد",
                "video": {
                    "file_id": "BAACAgIAAxk_VERCEL_VID",
                    "file_unique_id": "unique_vercel_vid",
                    "width": 1280,
                    "height": 720,
                    "duration": 18,
                    "file_size": 3_000_000,
                },
            },
        }

        with patch(
            "processing.video_processor.shutil.which", return_value=None
        ), patch(
            "processing.video_processor._resolve_imageio_ffmpeg_exe", return_value="/opt/ffmpeg"
        ), patch(
            "processing.video_processor.asyncio.create_subprocess_exec", side_effect=_fake_ffmpeg
        ):
            res = await process_webhook_payload(
                payload,
                bot=bot,
                channel_id="@KurdishGlobalNews",
                admin_chat_id=111222333,
                confirm_before_publish=False,
            )

        assert res["ok"] is True
        assert res["status"] == "published"
        assert res["video_watermarked"] is True
        assert bot._uploaded_payloads == [("file_bytes", wm_bytes)]
