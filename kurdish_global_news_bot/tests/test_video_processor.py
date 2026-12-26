"""
Unit tests for `processing/video_processor.py`:
- Exact KGN logo asset resolution (`assets/logo.png`) matching `card_generator.py`
- FFmpeg top-right overlay & libx264/aac/faststart command construction
- Streaming download size limits (Content-Length & mid-stream chunk cutoff)
- Async subprocess timeout/non-zero error handling & missing ffmpeg safeguard
- Temp file cleanup on both success and failure paths
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from processing.video_processor import (
    MAX_TELEGRAM_VIDEO_BYTES,
    build_ffmpeg_watermark_command,
    cleanup_video_file,
    compute_square_logo_size,
    download_and_brand_video,
    resolve_logo_path,
)


class _MockContentStream:
    """Async chunk iterator simulating streamed video download chunks."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def iter_chunked(self, _chunk_size: int):
        for chunk in self._chunks:
            yield chunk


class _MockGetContext:
    def __init__(self, response=None, error: BaseException | None = None) -> None:
        self._response = response
        self._error = error

    async def __aenter__(self):
        if self._error is not None:
            raise self._error
        return self._response

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _MockClientSession:
    def __init__(self, response=None, error: BaseException | None = None) -> None:
        self._response = response
        self._error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False

    def get(self, *_args, **_kwargs):
        return _MockGetContext(response=self._response, error=self._error)


class TestVideoProcessor:
    """Test FFmpeg branding, safety limits, and cleanup."""

    def test_resolve_logo_path_uses_existing_assets_logo(self):
        logo = resolve_logo_path()
        assert logo is not None
        assert logo.exists()
        assert logo.name == "logo.png"

    def test_assets_logo_is_square_rgba_png_with_transparent_corners(self):
        """Verify assets/logo.png is lossless RGBA PNG, square (w == h), and alpha == 0 at all 4 corners."""
        from PIL import Image

        logo = resolve_logo_path()
        assert logo is not None and logo.exists()
        with Image.open(logo) as im:
            assert im.format == "PNG"
            assert im.mode == "RGBA"
            w, h = im.size
            assert w == h and w >= 256
            assert im.getpixel((0, 0))[3] == 0
            assert im.getpixel((w - 1, 0))[3] == 0
            assert im.getpixel((0, h - 1))[3] == 0
            assert im.getpixel((w - 1, h - 1))[3] == 0
            assert im.getpixel((w // 2, h // 2))[3] == 255

    def test_build_ffmpeg_watermark_command_positions_logo_top_right_and_telegram_safe(self):
        cmd = build_ffmpeg_watermark_command(
            input_path="/tmp/in.mp4",
            logo_path="/tmp/logo.png",
            output_path="/tmp/out.mp4",
            ffmpeg_bin="ffmpeg",
        )
        assert cmd[0] == "ffmpeg"
        assert "/tmp/in.mp4" in cmd
        assert "/tmp/logo.png" in cmd
        assert str(cmd[-1]) == "/tmp/out.mp4"

        fc_idx = cmd.index("-filter_complex")
        filter_str = cmd[fc_idx + 1]
        assert "setsar=1" in filter_str
        assert "scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1" in filter_str
        assert "h=-2" not in filter_str
        assert "h='ow'" in filter_str
        assert "overlay=x=W-w-W*0.035:y=W*0.035" in filter_str
        assert "libx264" in cmd
        assert "veryfast" in cmd
        assert "yuv420p" in cmd
        assert "+faststart" in cmd
        assert "0:a?" in cmd
        assert "aac" in cmd

    def test_build_ffmpeg_watermark_command_locks_strict_1_to_1_square_when_logo_size_given(self):
        sq = compute_square_logo_size(1280, 720)
        assert sq == compute_square_logo_size(720, 1280) == compute_square_logo_size(720, 720)
        assert sq % 2 == 0 and sq == 78

        cmd = build_ffmpeg_watermark_command(
            input_path="/tmp/in.mp4",
            logo_path="/tmp/logo.png",
            output_path="/tmp/out.mp4",
            ffmpeg_bin="ffmpeg",
            logo_size=sq,
        )
        filter_str = cmd[cmd.index("-filter_complex") + 1]
        assert f"scale={sq}:{sq}:flags=lanczos,setsar=1" in filter_str
        assert "scale2ref" not in filter_str
        assert "setsar=1[vout]" in filter_str
        assert "overlay=x=W-w-W*0.035:y=W*0.035" in filter_str

    @pytest.mark.parametrize(
        "label,in_w,in_h,in_sar,exp_w,exp_h",
        [
            ("landscape_16x9", 1280, 720, "1/1", 1280, 720),
            ("vertical_9x16", 720, 1280, "1/1", 720, 1280),
            ("square_1x1", 720, 720, "1/1", 720, 720),
            ("anamorphic_4_3", 640, 480, "4/3", 852, 480),
        ],
    )
    def test_ffmpeg_watermark_preserves_1_to_1_circle_and_setsar_1(
        self, tmp_path, label, in_w, in_h, in_sar, exp_w, exp_h
    ):
        import json
        import shutil
        import subprocess
        from PIL import Image
        import numpy as np
        from processing.video_processor import _probe_video_display_dimensions

        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            pytest.skip("ffmpeg/ffprobe required for integration check")

        logo = resolve_logo_path()
        assert logo is not None

        raw_mp4 = tmp_path / f"raw_{label}.mp4"
        out_mp4 = tmp_path / f"out_{label}.mp4"
        frame_png = tmp_path / f"frame_{label}.png"

        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", f"color=c=0x00FF00:s={in_w}x{in_h}:r=24:d=1",
                "-vf", f"setsar={in_sar}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(raw_mp4),
            ],
            check=True,
        )

        dims = _probe_video_display_dimensions(raw_mp4)
        assert dims == (exp_w, exp_h)
        sq_size = compute_square_logo_size(*dims)

        cmd = build_ffmpeg_watermark_command(
            input_path=raw_mp4,
            logo_path=logo,
            output_path=out_mp4,
            logo_size=sq_size,
        )
        subprocess.run(cmd, check=True)

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(out_mp4)],
            capture_output=True, text=True, check=True,
        )
        vs = next(s for s in json.loads(probe.stdout)["streams"] if s["codec_type"] == "video")
        assert int(vs["width"]) == exp_w
        assert int(vs["height"]) == exp_h
        assert vs.get("sample_aspect_ratio") == "1:1"

        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(out_mp4), "-vframes", "1", str(frame_png)],
            check=True,
        )
        with Image.open(frame_png) as im:
            arr = np.array(im.convert("RGB")).astype(np.int32)
        bg = arr[10, 10]
        ys, xs = np.where(np.abs(arr - bg).max(axis=2) > 25)
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        assert abs(bw / bh - 1.0) <= 0.06, f"{label}: got {bw}x{bh}"
        assert abs(bw - sq_size) <= 4 and abs(bh - sq_size) <= 4

    @pytest.mark.asyncio
    async def test_build_subtle_watermark_scales_proportionally_without_hardcoded_oversized_logo(self, tmp_path):
        from processing.image_processor import stamp_kgn_logo_on_photo
        from processing.video_processor import (
            WATERMARK_LOGO_MAX_PX,
            WATERMARK_LOGO_MIN_PX,
            build_subtle_watermark_command,
        )

        # 1. Proportional sizing across low-res (240p/360p/480p) and high-res (720p/1080p/4K)
        assert compute_square_logo_size(240, 426) == 26
        assert compute_square_logo_size(360, 640) == 38
        assert compute_square_logo_size(640, 360) == 38
        assert compute_square_logo_size(854, 480) == 52
        assert compute_square_logo_size(1280, 720) == 78
        assert compute_square_logo_size(1920, 1080) == 118
        assert compute_square_logo_size(3840, 2160) == WATERMARK_LOGO_MAX_PX == 120
        assert WATERMARK_LOGO_MIN_PX == 24

        logo = resolve_logo_path()
        assert logo is not None

        # 2. FFmpeg >= 7 filter graph uses proportional reference scale (rw/rh), 0.78 opacity, and 12px padding
        with patch("processing.video_processor._detect_ffmpeg_major_version", return_value=7):
            cmd_v7 = build_subtle_watermark_command(
                "/tmp/lowres.mp4", "/tmp/out.mp4", logo_path=logo, ffmpeg_bin="/opt/ffmpeg7"
            )
        fc_v7 = cmd_v7[cmd_v7.index("-filter_complex") + 1]
        assert "min(rw,rh)*0.11" in fc_v7
        assert "min(120,max(24," in fc_v7
        assert "h='ow'" in fc_v7
        assert "format=rgba,colorchannelmixer=aa=0.78" in fc_v7
        assert "overlay=x=W-w-12:y=12" in fc_v7
        # Must NEVER evaluate main_w against the 1756px logo or hardcode 150-200px
        assert "main_w" not in fc_v7
        for bad_px in ("scale=150:", "scale=160:", "scale=180:", "scale=200:"):
            assert bad_px not in fc_v7

        # 3. FFmpeg 6 (Ubuntu 24.04) filter graph uses clamped scale2ref proportionally
        with patch("processing.video_processor._detect_ffmpeg_major_version", return_value=6):
            cmd_v6 = build_subtle_watermark_command(
                "/tmp/lowres.mp4", "/tmp/out.mp4", logo_path=logo, ffmpeg_bin="/usr/bin/ffmpeg6"
            )
        fc_v6 = cmd_v6[cmd_v6.index("-filter_complex") + 1]
        assert "scale2ref=w='min(120,max(24,trunc(min(main_w,main_h)*0.11/2)*2))':h='ow'" in fc_v6
        assert "format=rgba,colorchannelmixer=aa=0.78" in fc_v6
        assert "overlay=x=W-w-12:y=12" in fc_v6

        # 4. Album photo logo overlay scales proportionally on low-res 360x640 vs high-res 1280x720
        from PIL import Image
        import numpy as np

        for dims, expected_sq in (((360, 640), 38), ((1280, 720), 78)):
            src_img = tmp_path / f"photo_{dims[0]}x{dims[1]}.jpg"
            Image.new("RGB", dims, (0, 220, 0)).save(src_img, format="JPEG", quality=95)
            out_img, ok = stamp_kgn_logo_on_photo(src_img, logo_path=logo)
            try:
                assert ok is True
                with Image.open(out_img) as im:
                    arr = np.array(im.convert("RGB")).astype(np.int32)
                bg = arr[-10, 10]
                ys, xs = np.where(np.abs(arr - bg).max(axis=2) > 20)
                bw = int(xs.max() - xs.min() + 1)
                bh = int(ys.max() - ys.min() + 1)
                assert abs(bw - expected_sq) <= 4 and abs(bh - expected_sq) <= 4
                assert bw / min(dims) <= 0.13
            finally:
                out_img.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_returns_none_when_ffmpeg_missing_or_invalid_url(self):
        assert await download_and_brand_video("ftp://invalid.com/v.mp4") is None

        with patch("processing.video_processor.shutil.which", return_value=None), patch(
            "processing.video_processor._resolve_imageio_ffmpeg_exe", return_value=None
        ):
            res = await download_and_brand_video("https://cdn4.telegram-cdn.org/file/v1.mp4")
        assert res is None

        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("processing.video_processor.resolve_logo_path", return_value=None):
            res_no_logo = await download_and_brand_video("https://cdn4.telegram-cdn.org/file/v1.mp4")
        assert res_no_logo is None

    @pytest.mark.asyncio
    async def test_aborts_when_content_length_or_stream_exceeds_max_download_mb(self, tmp_path):
        created_temps: list[Path] = []

        def fake_create_temp(prefix: str, suffix: str) -> Path:
            p = tmp_path / f"{prefix}{len(created_temps)}{suffix}"
            p.touch()
            created_temps.append(p)
            return p

        # Case 1: Declared Content-Length exceeds 1 MB cap
        resp_hdr = MagicMock()
        resp_hdr.status = 200
        resp_hdr.headers = {"Content-Length": str(2 * 1024 * 1024)}
        resp_hdr.content = _MockContentStream([b"x" * 100])

        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("processing.video_processor.aiohttp.ClientSession", return_value=_MockClientSession(resp_hdr)), \
             patch("processing.video_processor._create_temp_path", side_effect=fake_create_temp):
            res1 = await download_and_brand_video(
                "https://cdn4.telegram-cdn.org/file/big_hdr.mp4",
                max_download_mb=1,
            )
        assert res1 is None
        assert created_temps == []

        # Case 2: No Content-Length, streamed bytes cross 1 MB mid-download -> aborts & cleans temp file
        resp_stream = MagicMock()
        resp_stream.status = 200
        resp_stream.headers = {}
        resp_stream.content = _MockContentStream([b"a" * (600 * 1024), b"b" * (600 * 1024)])

        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("processing.video_processor.aiohttp.ClientSession", return_value=_MockClientSession(resp_stream)), \
             patch("processing.video_processor._create_temp_path", side_effect=fake_create_temp):
            res2 = await download_and_brand_video(
                "https://cdn4.telegram-cdn.org/file/big_stream.mp4",
                max_download_mb=1,
            )
        assert res2 is None
        assert len(created_temps) == 1
        assert not created_temps[0].exists()

    @pytest.mark.asyncio
    async def test_download_and_brand_video_success_and_cleanup(self, tmp_path):
        created_paths: list[Path] = []

        def fake_create_temp(prefix: str, suffix: str) -> Path:
            p = tmp_path / f"{prefix}{len(created_paths)}{suffix}"
            p.touch()
            created_paths.append(p)
            return p

        resp_ok = MagicMock()
        resp_ok.status = 200
        resp_ok.headers = {"Content-Length": "1024"}
        resp_ok.content = _MockContentStream([b"\x00\x00\x00\x18ftypmp42" + b"0" * 512])

        recorded_cmd: list[str] = []

        async def fake_create_subproc(*cmd, **_kwargs):
            recorded_cmd.extend(cmd)
            out_file = Path(cmd[-1])
            out_file.write_bytes(b"BRANDED_MP4_DATA" * 100)
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("processing.video_processor.aiohttp.ClientSession", return_value=_MockClientSession(resp_ok)), \
             patch("processing.video_processor._create_temp_path", side_effect=fake_create_temp), \
             patch("processing.video_processor.asyncio.create_subprocess_exec", side_effect=fake_create_subproc):
            branded = await download_and_brand_video("https://cdn4.telegram-cdn.org/file/clip.mp4")

        assert branded is not None
        branded_path = Path(branded)
        assert branded_path.exists()
        assert branded_path.read_bytes().startswith(b"BRANDED_MP4_DATA")

        # Raw downloaded file MUST be cleaned up already
        assert len(created_paths) == 2
        assert not created_paths[0].exists()

        # Branded command includes existing KGN logo PNG
        logo = resolve_logo_path()
        assert logo is not None and str(logo) in recorded_cmd

        cleanup_video_file(branded)
        assert not branded_path.exists()

    @pytest.mark.asyncio
    async def test_ffmpeg_failure_timeout_and_oversize_output_cleanup_all_temp_files(self, tmp_path):
        def make_temp_factory():
            paths: list[Path] = []

            def factory(prefix: str, suffix: str) -> Path:
                p = tmp_path / f"{prefix}{len(paths)}{suffix}"
                p.touch()
                paths.append(p)
                return p

            return paths, factory

        def ok_session():
            resp = MagicMock()
            resp.status = 200
            resp.headers = {"Content-Length": "256"}
            resp.content = _MockContentStream([b"video-bytes"])
            return _MockClientSession(resp)

        # Case A: FFmpeg non-zero exit
        paths_a, fact_a = make_temp_factory()

        async def subproc_fail(*_cmd, **_kwargs):
            proc = MagicMock()
            proc.returncode = 1
            proc.communicate = AsyncMock(return_value=(b"", b"codec error"))
            return proc

        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("processing.video_processor.aiohttp.ClientSession", return_value=ok_session()), \
             patch("processing.video_processor._create_temp_path", side_effect=fact_a), \
             patch("processing.video_processor.asyncio.create_subprocess_exec", side_effect=subproc_fail):
            assert await download_and_brand_video("https://cdn4.telegram-cdn.org/file/a.mp4") is None
        assert all(not p.exists() for p in paths_a)

        # Case B: FFmpeg timeout kills process and cleans temp files
        paths_b, fact_b = make_temp_factory()
        kill_mock = MagicMock()

        async def subproc_timeout(*_cmd, **_kwargs):
            proc = MagicMock()
            proc.returncode = None
            proc.kill = kill_mock
            proc.wait = AsyncMock()
            proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError())
            return proc

        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("processing.video_processor.aiohttp.ClientSession", return_value=ok_session()), \
             patch("processing.video_processor._create_temp_path", side_effect=fact_b), \
             patch("processing.video_processor.asyncio.create_subprocess_exec", side_effect=subproc_timeout):
            assert await download_and_brand_video("https://cdn4.telegram-cdn.org/file/b.mp4", timeout_sec=5) is None
        kill_mock.assert_called_once()
        assert all(not p.exists() for p in paths_b)

        # Case C: Output exceeds 48 MB Telegram cap -> rejected & cleaned up
        paths_c, fact_c = make_temp_factory()

        async def subproc_huge(*cmd, **_kwargs):
            Path(cmd[-1]).write_bytes(b"0" * 16)
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate = AsyncMock(return_value=(b"", b""))
            return proc

        with patch("processing.video_processor.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("processing.video_processor.MAX_TELEGRAM_VIDEO_BYTES", 8), \
             patch("processing.video_processor.aiohttp.ClientSession", return_value=ok_session()), \
             patch("processing.video_processor._create_temp_path", side_effect=fact_c), \
             patch("processing.video_processor.asyncio.create_subprocess_exec", side_effect=subproc_huge):
            assert await download_and_brand_video("https://cdn4.telegram-cdn.org/file/c.mp4") is None
        assert all(not p.exists() for p in paths_c)
