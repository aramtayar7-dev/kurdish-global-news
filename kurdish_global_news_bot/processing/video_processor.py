"""
Kurdish Global News Bot — Async Video Downloader & KGN Logo Watermarker

Downloads direct MP4 video clips from public news sources with strict size/timeout
caps and overlays the transparent circular KGN logo (`assets/logo.png`) cleanly in
the top-right corner using non-blocking FFmpeg (`asyncio.create_subprocess_exec`).
"""

from __future__ import annotations

import asyncio
import contextvars
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Optional
from urllib.parse import urlparse

import aiohttp

import config
from config import ASSETS_DIR
from core.url_security import (
    is_redirect_status,
    is_safe_public_url,
    resolve_safe_redirect_url,
)
from processing.video_watermark_detector import (
    choose_kgn_corner,
    detect_video_watermarks,
    has_third_party_repost_marker,
)

logger = logging.getLogger("processing.video_processor")
_MAX_VIDEO_REDIRECTS = 5

DEFAULT_MAX_DOWNLOAD_MB = 30
DEFAULT_TIMEOUT_SEC = 90
MIN_VIDEO_DURATION_SEC = 3.0
MAX_TELEGRAM_VIDEO_BYTES = 48 * 1024 * 1024  # Strictly under Telegram Bot API 50 MB limit
_DOWNLOAD_CHUNK_BYTES = 64 * 1024


@dataclass
class VideoProbeResult:
    """Result of local `ffprobe` validation on a downloaded video file."""
    valid: bool = False
    width: int = 0
    height: int = 0
    duration: float = 0.0
    file_size_bytes: int = 0
    codec_name: str = ""
    reason: str = ""


def validate_video_probe(
    probe: VideoProbeResult,
    *,
    min_duration_sec: float = MIN_VIDEO_DURATION_SEC,
) -> tuple[bool, str]:
    """
    Validate probed video metadata permissively for news clips:
      - Accepts short clips down to `min_duration_sec` (default 3.0s).
      - Accepts ALL aspect ratios (landscape 16:9, vertical/portrait 9:16, square/round 1:1).
      - Accepts low-resolution Telegram clips (e.g., 360x360 / 384x384 round videos) without
        rejecting for square aspect ratio, portrait orientation, or low resolution.
    """
    if not probe.valid:
        return False, probe.reason or "invalid_video_probe"
    if probe.width <= 0 or probe.height <= 0:
        return False, f"invalid_dimensions:{probe.width}x{probe.height}"
    if probe.duration < float(min_duration_sec):
        return False, f"duration_too_short:{probe.duration:.2f}s<{float(min_duration_sec):.1f}s"
    return True, "ok"


def _probe_video_file_sync(video_path: Path, timeout_sec: float = 15.0) -> VideoProbeResult:
    if not video_path.exists():
        return VideoProbeResult(valid=False, reason="file_missing")
    file_size = video_path.stat().st_size
    if file_size <= 0:
        return VideoProbeResult(valid=False, file_size_bytes=0, reason="empty_file")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return VideoProbeResult(valid=False, file_size_bytes=file_size, reason="ffprobe_unavailable")
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v", "error",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return VideoProbeResult(valid=False, file_size_bytes=file_size, reason=f"ffprobe_failed:{(proc.stderr or '')[:120]}")
        payload = json.loads(proc.stdout)
        streams = payload.get("streams") or []
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if v_stream is None:
            return VideoProbeResult(valid=False, file_size_bytes=file_size, reason="no_video_stream")
        width = int(v_stream.get("width") or 0)
        height = int(v_stream.get("height") or 0)
        dur_raw = v_stream.get("duration") or (payload.get("format") or {}).get("duration") or "0"
        try:
            duration = float(dur_raw)
        except (TypeError, ValueError):
            duration = 0.0
        if width <= 0 or height <= 0 or duration <= 0.0:
            return VideoProbeResult(valid=False, width=width, height=height, duration=duration, file_size_bytes=file_size, reason="invalid_video_metadata")
        return VideoProbeResult(valid=True, width=width, height=height, duration=duration, file_size_bytes=file_size, codec_name=str(v_stream.get("codec_name") or ""))
    except Exception as exc:
        return VideoProbeResult(valid=False, file_size_bytes=file_size, reason=f"ffprobe_error:{exc}")


async def probe_video_file(video_path: Path, timeout_sec: float = 15.0) -> VideoProbeResult:
    """Async wrapper around `ffprobe` validation."""
    return await asyncio.to_thread(_probe_video_file_sync, video_path, timeout_sec)


def build_ffmpeg_compress_ultrafast_command(
    input_path: str | Path,
    output_path: str | Path,
    *,
    crf: int = 28,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """
    Build fast FFmpeg compression command (`-crf 28 -preset ultrafast`) to shrink
    48–100 MB HD Telethon videos below Telegram's 48 MB upload limit while keeping
    square pixels (`setsar=1`) and streaming-ready MP4 (`yuv420p`, `+faststart`).
    """
    return [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vf",
        (
            "scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1,"
            "scale='if(gte(iw,ih),min(1280,iw),min(720,iw))':'if(gte(iw,ih),min(720,ih),min(1280,ih))':force_original_aspect_ratio=decrease,"
            "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1"
        ),
        "-c:v",
        "libx264",
        "-crf",
        str(int(crf)),
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        str(output_path),
    ]


def _resolve_imageio_ffmpeg_exe() -> Optional[str]:
    """Return static ffmpeg binary path bundled by `imageio-ffmpeg` if installed, else None."""
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return str(exe).strip() if exe else None
    except Exception:
        return None


def resolve_ffmpeg_binary() -> Optional[str]:
    """
    Resolve ffmpeg executable via system PATH (`shutil.which('ffmpeg')`) first,
    falling back to `imageio_ffmpeg.get_ffmpeg_exe()` for serverless runtimes (e.g., Vercel)
    where system `ffmpeg` is not installed.
    """
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    return _resolve_imageio_ffmpeg_exe()


async def compress_video_ultrafast_for_telegram(
    input_path: Path,
    *,
    target_max_bytes: int = MAX_TELEGRAM_VIDEO_BYTES,
    timeout_sec: float = 90.0,
) -> Optional[Path]:
    """
    Compress a 48–100 MB video down below `target_max_bytes` (default 48 MB) using
    `ffmpeg -crf 28 -preset ultrafast`, falling back to a tighter bitrate/CRF pass
    only if the first pass is still above `target_max_bytes`.
    """
    ffmpeg_bin = resolve_ffmpeg_binary()
    if not ffmpeg_bin or not input_path.exists():
        return None

    out_path = await asyncio.to_thread(_create_temp_path, "kgn_comp_uf_", ".mp4")
    cmd = build_ffmpeg_compress_ultrafast_command(
        input_path,
        out_path,
        crf=28,
        ffmpeg_bin=ffmpeg_bin,
    )
    proc: Optional[asyncio.subprocess.Process] = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        if proc.returncode == 0 and out_path.exists():
            out_size = out_path.stat().st_size
            if 0 < out_size <= target_max_bytes:
                return out_path
            if out_size > target_max_bytes:
                # Second pass: bitrate-targeted compression if CRF 28 remained > 48 MB
                probe = await probe_video_file(out_path)
                if probe.valid and probe.duration > 0:
                    tight = await compress_video_for_telegram(
                        out_path,
                        probe.duration,
                        target_max_bytes=int(target_max_bytes * 0.90),
                        timeout_sec=timeout_sec,
                    )
                    cleanup_video_file(out_path)
                    if tight is not None and tight.exists() and 0 < tight.stat().st_size <= target_max_bytes:
                        return tight
                    cleanup_video_file(tight)
                    return None
        cleanup_video_file(out_path)
        return None
    except Exception:
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
        cleanup_video_file(out_path)
        return None


async def compress_video_for_telegram(
    input_path: Path,
    duration_sec: float,
    *,
    target_max_bytes: int = 44 * 1024 * 1024,
    timeout_sec: float = 90.0,
) -> Optional[Path]:
    """Re-encode an oversized video (>48 MB) to fit cleanly under Telegram's 48 MB limit."""
    ffmpeg_bin = resolve_ffmpeg_binary()
    if not ffmpeg_bin or not input_path.exists():
        return None
    dur = max(1.0, float(duration_sec or 1.0))
    audio_bps = 96_000
    total_bps = int((target_max_bytes * 8) / dur)
    video_bps = max(250_000, min(2_500_000, total_bps - audio_bps))
    with tempfile.NamedTemporaryFile(prefix="kgn_comp_", suffix=".mp4", delete=False) as tmp:
        out_path = Path(tmp.name)
    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(input_path),
        "-vf", (
            "scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1,"
            "scale='if(gte(iw,ih),min(1280,iw),min(720,iw))':'if(gte(iw,ih),min(720,ih),min(1280,ih))':force_original_aspect_ratio=decrease,"
            "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1"
        ),
        "-c:v", "libx264", "-preset", "veryfast",
        "-b:v", str(video_bps), "-maxrate", str(int(video_bps * 1.25)), "-bufsize", str(int(video_bps * 2.0)),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "96k",
        str(out_path),
    ]
    proc: Optional[asyncio.subprocess.Process] = None
    try:
        proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            return out_path
        cleanup_video_file(out_path)
        return None
    except Exception:
        if proc and proc.returncode is None:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
        cleanup_video_file(out_path)
        return None

_WATERMARK_POLICY_CTX: contextvars.ContextVar[Optional[dict[str, object]]] = contextvars.ContextVar(
    "kgn_video_watermark_policy", default=None
)
_LAST_VIDEO_FALLBACK_CTX: contextvars.ContextVar[Optional[dict[str, str]]] = contextvars.ContextVar(
    "kgn_last_video_fallback_info", default=None
)


def get_last_video_fallback_info() -> Optional[dict[str, str]]:
    """Return fallback metadata (`reason`, `thumbnail_url`, `media_type`) from the last video fetch."""
    return _LAST_VIDEO_FALLBACK_CTX.get()


def _record_video_fallback(reason: str, *, thumbnail_url: str = "", media_type: str = "video") -> None:
    """Persist exact video failure reason in contextvar so callers log exact fallback diagnostics."""
    _LAST_VIDEO_FALLBACK_CTX.set(
        {
            "reason": str(reason or "unknown_video_failure")[:240],
            "thumbnail_url": str(thumbnail_url or ""),
            "media_type": str(media_type or "video"),
        }
    )


class WatermarkRejectedError(Exception):
    """Raised when an unofficial/reposted video violates the strict no-watermark policy."""


def get_watermark_policy_context() -> Optional[dict[str, object]]:
    """Return active per-publish video watermark policy context if set."""
    return _WATERMARK_POLICY_CTX.get()

_DOWNLOAD_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "video/mp4,video/*;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
_TELEGRAM_VIDEO_CDN_DOMAINS: tuple[str, ...] = (
    "t.me",
    "telesco.pe",
    "telegram-cdn.org",
    "cdn-telegram.org",
    "telegram.org",
)


def _is_telegram_video_cdn_url(url: str) -> bool:
    """Return True if URL points to Telegram public web / CDN hosts requiring `Referer: https://t.me/`."""
    try:
        host = (urlparse((url or "").strip()).hostname or "").strip().lower().rstrip(".")
    except Exception:
        return False
    if not host:
        return False
    return any(host == dom or host.endswith(f".{dom}") for dom in _TELEGRAM_VIDEO_CDN_DOMAINS)


def build_video_download_headers(url: str) -> dict[str, str]:
    """Build browser-like HTTP headers, adding `Referer: https://t.me/` for Telegram/telesco.pe CDNs."""
    headers = dict(_DOWNLOAD_HEADERS)
    if _is_telegram_video_cdn_url(url):
        headers["Referer"] = "https://t.me/"
    return headers

_ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm"}


def resolve_logo_path(assets_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate the existing transparent circular KGN logo PNG without modifying card_generator."""
    base = assets_dir or ASSETS_DIR
    for candidate in (base / "logo.png", base.parent / "logo.png"):
        if candidate.exists():
            return candidate
    return None


def cleanup_video_file(file_path: Optional[str | Path]) -> None:
    """Safely remove a temporary video file, suppressing OS cleanup errors."""
    if not file_path:
        return
    try:
        Path(file_path).unlink(missing_ok=True)
    except Exception as exc:
        logger.debug("Temp video cleanup skipped (%s): %s", file_path, exc)


_OVERLAY_EXPRESSIONS: dict[str, str] = {
    "top_right": "W-w-W*0.035:y=W*0.035",
    "top_left": "W*0.035:y=W*0.035",
    "bottom_right": "W-w-W*0.035:y=H-h-W*0.035",
    "bottom_left": "W*0.035:y=H-h-W*0.035",
}
_SUBTLE_OVERLAY_EXPRESSIONS: dict[str, str] = {
    "top_right": "W-w-12:y=12",
    "top_left": "12:y=12",
    "bottom_right": "W-w-12:y=H-h-12",
    "bottom_left": "12:y=H-h-12",
}

WATERMARK_LOGO_SCALE_RATIO: float = 0.11  # ~10-11% of video/photo shorter side
WATERMARK_LOGO_MIN_PX: int = 24  # Clean subtle floor for low-res 240p/360p videos
WATERMARK_LOGO_MAX_PX: int = 120  # Clean subtle ceiling for high-res 1080p/4K videos

_FFMPEG_MAJOR_VERSION_CACHE: dict[str, int] = {}
_FFMPEG_VERSION_RE = re.compile(r"ffmpeg\s+version\s+(?:n)?(\d+)\.", re.IGNORECASE)
_FFMPEG_STREAM_DIM_RE = re.compile(
    r"Stream\s+#\d+:\d+.*?Video:.*?(?:,\s*|\s)(\d{2,5})x(\d{2,5})(?:\s*\[SAR\s+(\d+:\d+))?",
    re.IGNORECASE,
)
_FFMPEG_ROTATION_RE = re.compile(r"rotation\s+of\s+(-?\d+(?:\.\d+)?)\s+degrees", re.IGNORECASE)


def compute_square_logo_size(width: int, height: int) -> int:
    """
    Compute a strict even 1:1 square watermark size (~10–11% of the video/photo's
    shorter side, clamped cleanly to `[WATERMARK_LOGO_MIN_PX, WATERMARK_LOGO_MAX_PX]`)
    so low-res 360p/480p clips get a subtle ~38px/52px mark instead of an oversized badge.
    """
    short_side = min(max(1, int(width)), max(1, int(height)))
    raw_dim = max(
        WATERMARK_LOGO_MIN_PX,
        min(WATERMARK_LOGO_MAX_PX, int(short_side * WATERMARK_LOGO_SCALE_RATIO)),
    )
    return max(WATERMARK_LOGO_MIN_PX, raw_dim - (raw_dim % 2))


def _detect_ffmpeg_major_version(ffmpeg_bin: str) -> int:
    """
    Return the major version integer of `ffmpeg_bin` (cached per executable path).
    Defaults to `7` when the binary cannot be executed (e.g., mocked path in unit tests),
    so modern `scale=w=...rw,rh...` syntax is preferred by default.
    """
    key = str(ffmpeg_bin or "").strip()
    if key in _FFMPEG_MAJOR_VERSION_CACHE:
        return _FFMPEG_MAJOR_VERSION_CACHE[key]
    major = 7
    try:
        resolved = key if Path(key).exists() else (shutil.which(key) or "")
        if resolved:
            proc = subprocess.run(
                [resolved, "-version"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            first_line = (proc.stdout or "").splitlines()[0] if proc.stdout else ""
            m = _FFMPEG_VERSION_RE.search(first_line)
            if m:
                major = int(m.group(1))
    except Exception:
        major = 7
    _FFMPEG_MAJOR_VERSION_CACHE[key] = major
    return major


def _build_proportional_logo_filter_clause(ffmpeg_bin: str) -> str:
    """
    Build the FFmpeg filter_complex clause that scales `[logo_sq]` proportionally to
    ~10–11% of `[base_sq]`'s shorter dimension (`[WATERMARK_LOGO_MIN_PX, WATERMARK_LOGO_MAX_PX]`):
      - FFmpeg >= 7: uses native two-input `scale` with `rw`/`rh` (reference width/height)
        because FFmpeg 7+ deprecated `scale2ref` and evaluates `main_w`/`main_h` against the
        1756px logo instead of the video.
      - FFmpeg <= 6 (e.g. Ubuntu 24.04): uses `scale2ref` with `main_w`/`main_h`.
    Outputs `[base]` and `[logo]` streams ready for `overlay`.
    """
    lo = WATERMARK_LOGO_MIN_PX
    hi = WATERMARK_LOGO_MAX_PX
    ratio = f"{WATERMARK_LOGO_SCALE_RATIO:.2f}"
    if _detect_ffmpeg_major_version(ffmpeg_bin) >= 7:
        return (
            "[base_sq]split[base][base_ref];"
            f"[logo_sq][base_ref]scale=w='min({hi},max({lo},trunc(min(rw,rh)*{ratio}/2)*2))':h='ow':flags=lanczos,"
            "setsar=1,format=rgba[logo];"
        )
    return (
        f"[logo_sq][base_sq]scale2ref=w='min({hi},max({lo},trunc(min(main_w,main_h)*{ratio}/2)*2))':h='ow'[logo_scaled][base];"
        "[logo_scaled]setsar=1,format=rgba[logo];"
    )


def _parse_sar_ratio(raw_sar: Optional[str]) -> float:
    if not raw_sar or raw_sar in ("0:1", "0/1", "N/A"):
        return 1.0
    sep = ":" if ":" in raw_sar else ("/" if "/" in raw_sar else "")
    if not sep:
        return 1.0
    try:
        num_s, den_s = raw_sar.split(sep, 1)
        num, den = float(num_s), float(den_s)
        if num > 0 and den > 0:
            return num / den
    except (ValueError, ZeroDivisionError):
        return 1.0
    return 1.0


def _probe_video_display_dimensions_via_ffmpeg(
    input_path: Path, timeout_sec: float = 8.0
) -> Optional[tuple[int, int]]:
    """
    Fallback dimension probe using `ffmpeg -hide_banner -i <file>` stderr parsing
    for serverless runtimes (e.g., Vercel with `imageio-ffmpeg`) where `ffprobe` is absent.
    """
    ffmpeg_bin = resolve_ffmpeg_binary()
    if not ffmpeg_bin or not Path(ffmpeg_bin).exists():
        return None
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-i", str(input_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        stderr = proc.stderr or ""
        m = _FFMPEG_STREAM_DIM_RE.search(stderr)
        if not m:
            return None
        raw_w = int(m.group(1))
        raw_h = int(m.group(2))
        if raw_w <= 0 or raw_h <= 0:
            return None
        sar = _parse_sar_ratio(m.group(3))
        disp_w = max(2, (int(raw_w * sar) // 2) * 2)
        disp_h = max(2, (raw_h // 2) * 2)
        rot_m = _FFMPEG_ROTATION_RE.search(stderr)
        if rot_m:
            try:
                if abs(int(float(rot_m.group(1)))) % 180 == 90:
                    disp_w, disp_h = disp_h, disp_w
            except (TypeError, ValueError):
                pass
        return (disp_w, disp_h)
    except Exception:
        return None


def _probe_video_display_dimensions(input_path: Path, timeout_sec: float = 10.0) -> Optional[tuple[int, int]]:
    """Probe effective square-pixel (width, height) via ffprobe, with `ffmpeg -i` fallback."""
    if not input_path.exists() or input_path.stat().st_size <= 0:
        return None
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin or "ffprobe" not in Path(ffprobe_bin).name.lower():
        return _probe_video_display_dimensions_via_ffmpeg(input_path, timeout_sec=timeout_sec)
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,sample_aspect_ratio:stream_tags=rotate:stream_side_data=rotation",
                "-of",
                "json",
                str(input_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return _probe_video_display_dimensions_via_ffmpeg(input_path, timeout_sec=timeout_sec)
        streams = json.loads(proc.stdout).get("streams") or []
        if not streams:
            return _probe_video_display_dimensions_via_ffmpeg(input_path, timeout_sec=timeout_sec)
        stream = streams[0]
        raw_w = int(stream.get("width") or 0)
        raw_h = int(stream.get("height") or 0)
        if raw_w <= 0 or raw_h <= 0:
            return _probe_video_display_dimensions_via_ffmpeg(input_path, timeout_sec=timeout_sec)

        sar = _parse_sar_ratio(stream.get("sample_aspect_ratio"))
        disp_w = max(2, (int(raw_w * sar) // 2) * 2)
        disp_h = max(2, (raw_h // 2) * 2)

        rotation = 0
        tags = stream.get("tags") or {}
        if tags.get("rotate") is not None:
            try:
                rotation = int(float(tags["rotate"]))
            except (TypeError, ValueError):
                rotation = 0
        else:
            for sd in stream.get("side_data_list") or []:
                if sd.get("rotation") is not None:
                    try:
                        rotation = int(float(sd["rotation"]))
                        break
                    except (TypeError, ValueError):
                        pass

        if abs(rotation) % 180 == 90:
            disp_w, disp_h = disp_h, disp_w
        return (disp_w, disp_h)
    except Exception:
        return _probe_video_display_dimensions_via_ffmpeg(input_path, timeout_sec=timeout_sec)


def build_ffmpeg_watermark_command(
    input_path: str | Path,
    logo_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin: str = "ffmpeg",
    corner: str = "top_right",
    logo_size: Optional[int] = None,
) -> list[str]:
    """
    Build the FFmpeg argv list that:
      - Normalizes the base video to true square pixels (`setsar=1`) and even dimensions so
        anamorphic SAR never stretches the circular logo.
      - Fits the logo into a strict 1:1 square (`width == height`, `setsar=1`) preserving its
        exact aspect ratio (~11% of the video's shorter side) so it never renders as an oval.
      - Overlays the logo in the specified corner (default: top_right) with ~3.5% margin
        to avoid overlapping recognized official news channel bugs.
      - Preserves audio if present (`-map 0:a? -c:a aac -b:a 128k`) without failing on muted videos.
    """
    overlay_coords = _OVERLAY_EXPRESSIONS.get(
        (corner or "top_right").strip().lower(),
        _OVERLAY_EXPRESSIONS["top_right"],
    )
    base_norm = "[0:v]scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1[base_sq];"
    logo_square_fit = (
        "[1:v]format=rgba,setsar=1,"
        "scale='max(iw,ih)':'max(iw,ih)':force_original_aspect_ratio=decrease,"
        "pad='max(iw,ih)':'max(iw,ih)':'(ow-iw)/2':'(oh-ih)/2':color=0x00000000,"
        "setsar=1[logo_sq];"
    )
    if logo_size is not None and int(logo_size) > 0:
        sq = max(WATERMARK_LOGO_MIN_PX, min(WATERMARK_LOGO_MAX_PX, int(logo_size)))
        sq = max(WATERMARK_LOGO_MIN_PX, sq - (sq % 2))
        filter_complex = (
            f"{base_norm}"
            f"{logo_square_fit}"
            f"[logo_sq]scale={sq}:{sq}:flags=lanczos,setsar=1,format=rgba[logo];"
            f"[base_sq][logo]overlay=x={overlay_coords}:format=auto,"
            "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1[vout]"
        )
    else:
        prop_clause = _build_proportional_logo_filter_clause(ffmpeg_bin)
        filter_complex = (
            f"{base_norm}"
            f"{logo_square_fit}"
            f"{prop_clause}"
            f"[base][logo]overlay=x={overlay_coords}:format=auto,"
            "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1[vout]"
        )
    return [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-i",
        str(logo_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(output_path),
    ]


def _escape_ffmpeg_drawtext(text: str) -> str:
    """Escape special characters for FFmpeg `drawtext` filter expression safely."""
    escaped = (text or "").replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return escaped.replace("%", "\\%")


def build_subtle_watermark_command(
    input_path: str | Path,
    output_path: str | Path,
    *,
    logo_path: Optional[str | Path] = None,
    watermark_text: Optional[str] = None,
    ffmpeg_bin: str = "ffmpeg",
    corner: str = "top_right",
    opacity: float = 0.78,
    logo_size: Optional[int] = None,
) -> list[str]:
    """
    Build a fast, subtle semi-transparent corner watermark FFmpeg command using
    `-preset ultrafast -crf 26 -c:a copy`:
      - Prefers the existing channel logo PNG in `assets/` when `logo_path` is provided
        (applying subtle alpha via `colorchannelmixer=aa=<opacity>` and strict 1:1 `setsar=1`).
      - Falls back cleanly to semi-transparent text (`@KurdishGlobalNews`) via `drawtext`
        when no logo PNG is available.
    """
    eff_opacity = max(0.25, min(1.0, float(opacity)))
    norm_corner = (corner or "top_right").strip().lower()
    if logo_path is not None and Path(logo_path).exists():
        overlay_coords = _SUBTLE_OVERLAY_EXPRESSIONS.get(
            norm_corner, _SUBTLE_OVERLAY_EXPRESSIONS["top_right"]
        )
        base_norm = "[0:v]scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1[base_sq];"
        logo_square_fit = (
            f"[1:v]format=rgba,colorchannelmixer=aa={eff_opacity:.2f},setsar=1,"
            "scale='max(iw,ih)':'max(iw,ih)':force_original_aspect_ratio=decrease,"
            "pad='max(iw,ih)':'max(iw,ih)':'(ow-iw)/2':'(oh-ih)/2':color=0x00000000,"
            "setsar=1[logo_sq];"
        )
        if logo_size is not None and int(logo_size) > 0:
            sq = max(WATERMARK_LOGO_MIN_PX, min(WATERMARK_LOGO_MAX_PX, int(logo_size)))
            sq = max(WATERMARK_LOGO_MIN_PX, sq - (sq % 2))
            filter_complex = (
                f"{base_norm}{logo_square_fit}"
                f"[logo_sq]scale={sq}:{sq}:flags=lanczos,setsar=1,format=rgba[logo];"
                f"[base_sq][logo]overlay=x={overlay_coords}:format=auto,"
                "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1[vout]"
            )
        else:
            prop_clause = _build_proportional_logo_filter_clause(ffmpeg_bin)
            filter_complex = (
                f"{base_norm}{logo_square_fit}"
                f"{prop_clause}"
                f"[base][logo]overlay=x={overlay_coords}:format=auto,"
                "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1[vout]"
            )
        return [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-i",
            str(logo_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "copy",
            str(output_path),
        ]

    # Semi-transparent text fallback (`@KurdishGlobalNews`) in bottom-left or requested corner
    raw_text = (
        watermark_text
        if watermark_text is not None
        else getattr(config, "BRAND_WATERMARK_TEXT", "@KurdishGlobalNews")
    ) or "@KurdishGlobalNews"
    safe_text = _escape_ffmpeg_drawtext(str(raw_text).strip())
    text_coords = {
        "top_right": "x=w-tw-24:y=24",
        "top_left": "x=24:y=24",
        "bottom_right": "x=w-tw-24:y=h-th-24",
        "bottom_left": "x=24:y=h-th-24",
    }.get(norm_corner, "x=24:y=h-th-24")
    vf = (
        "scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1,"
        f"drawtext=text='{safe_text}':{text_coords}:"
        "fontsize=max(18\\,min(28\\,h/30)):"
        "fontcolor=white@0.65:shadowcolor=black@0.45:shadowx=1:shadowy=1:"
        "box=1:boxcolor=black@0.25:boxborderw=6"
    )
    return [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vf",
        vf,
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "26",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "copy",
        str(output_path),
    ]


async def apply_brand_watermark(
    input_path: str | Path,
    *,
    timeout_sec: float = 45.0,
    logo_path: Optional[Path] = None,
    watermark_text: Optional[str] = None,
    corner: str = "top_right",
    output_dir: Optional[str | Path] = None,
) -> tuple[str, bool]:
    """
    Apply subtle semi-transparent KGN corner watermark to a prepared local `.mp4` file
    using fast FFmpeg encoding (`-preset ultrafast -crf 26 -c:a copy`).

    NEVER drops a video because watermarking failed:
      - If `BRAND_VIDEO_WATERMARK` is False, returns `(str(input_path), False)`.
      - If `ffmpeg` is missing, exits non-zero, times out, or produces empty/oversized output,
        logs a clear `WARNING`, cleans up any partial output, and safely returns `(str(input_path), False)`.
    """
    src_path = Path(input_path)
    if not bool(getattr(config, "BRAND_VIDEO_WATERMARK", True)):
        return str(src_path), False

    if not src_path.exists() or src_path.stat().st_size <= 0:
        logger.warning("Subtle video watermark skipped (source missing/empty): %s", src_path)
        return str(src_path), False

    ffmpeg_bin = resolve_ffmpeg_binary()
    if not ffmpeg_bin:
        logger.warning(
            "ffmpeg not found on PATH or via imageio-ffmpeg; uploading original video without watermark (%s).",
            src_path.name,
        )
        return str(src_path), False

    resolved_logo = logo_path if logo_path is not None else resolve_logo_path()
    output_path: Optional[Path] = None
    proc: Optional[asyncio.subprocess.Process] = None
    try:
        if output_dir is not None:
            output_path = await asyncio.to_thread(
                _create_temp_path, "kgn_subtle_wm_", ".mp4", output_dir
            )
        else:
            output_path = await asyncio.to_thread(_create_temp_path, "kgn_subtle_wm_", ".mp4")
        probed_dims = await asyncio.to_thread(_probe_video_display_dimensions, src_path)
        logo_size = compute_square_logo_size(*probed_dims) if probed_dims else None
        cmd = build_subtle_watermark_command(
            input_path=src_path,
            output_path=output_path,
            logo_path=resolved_logo,
            watermark_text=watermark_text,
            ffmpeg_bin=ffmpeg_bin,
            corner=corner,
            logo_size=logo_size,
        )
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=float(timeout_sec))

        if proc.returncode != 0:
            err_msg = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()
            logger.warning(
                "Subtle video watermark ffmpeg failed (exit=%s); falling back to original video: %s",
                proc.returncode,
                err_msg[:200] or "unknown error",
            )
            cleanup_video_file(output_path)
            return str(src_path), False

        if not output_path.exists() or output_path.stat().st_size <= 0:
            logger.warning(
                "Subtle video watermark produced empty output; falling back to original video."
            )
            cleanup_video_file(output_path)
            return str(src_path), False

        if output_path.stat().st_size > MAX_TELEGRAM_VIDEO_BYTES:
            logger.warning(
                "Subtle watermarked video (%d bytes) exceeds Telegram 48 MB cap; falling back to original video.",
                output_path.stat().st_size,
            )
            cleanup_video_file(output_path)
            return str(src_path), False

        return str(output_path), True

    except asyncio.TimeoutError:
        logger.warning(
            "Subtle video watermark timed out after %ss; falling back to original video.",
            timeout_sec,
        )
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
        cleanup_video_file(output_path)
        return str(src_path), False
    except Exception as exc:
        logger.warning(
            "Subtle video watermark error (%s); falling back to original video.",
            str(exc)[:180],
        )
        cleanup_video_file(output_path)
        return str(src_path), False


def _guess_video_suffix(video_url: str) -> str:
    """Determine safe temp file extension from video URL."""
    path = urlparse(video_url).path
    ext = Path(path).suffix.lower() if path else ""
    return ext if ext in _ALLOWED_VIDEO_EXTENSIONS else ".mp4"


def _create_temp_path(
    prefix: str,
    suffix: str,
    directory: Optional[str | Path] = None,
) -> Path:
    """Create a closed named temp file and return its Path."""
    dir_arg = str(directory) if directory is not None else None
    with tempfile.NamedTemporaryFile(prefix=prefix, suffix=suffix, dir=dir_arg, delete=False) as tmp:
        return Path(tmp.name)


async def _download_video_to_temp(
    video_url: str,
    max_bytes: int,
    timeout_sec: float,
) -> Optional[Path]:
    """Stream-download video to a temp file with SSRF/redirect guards and strict max_bytes cap."""
    if not is_safe_public_url(video_url):
        _record_video_fallback("unsafe_video_url")
        logger.warning("Unsafe video URL rejected: %s", str(video_url)[:90])
        return None

    raw_path: Optional[Path] = None
    try:
        timeout = aiohttp.ClientTimeout(total=timeout_sec)
        async with aiohttp.ClientSession(timeout=timeout, headers=_DOWNLOAD_HEADERS) as session:
            current_url = video_url.strip()
            for hop in range(_MAX_VIDEO_REDIRECTS + 1):
                if not is_safe_public_url(current_url):
                    _record_video_fallback("unsafe_video_redirect_url")
                    logger.warning("Unsafe video redirect URL rejected: %s", current_url[:90])
                    return None

                req_headers = build_video_download_headers(current_url)

                async with session.get(current_url, headers=req_headers, allow_redirects=False) as resp:
                    if is_redirect_status(resp.status):
                        if hop >= _MAX_VIDEO_REDIRECTS:
                            _record_video_fallback("video_download_too_many_redirects")
                            logger.warning("Video download exceeded max redirects: %s", video_url[:90])
                            return None
                        next_url = resolve_safe_redirect_url(
                            current_url, resp.headers.get("Location")
                        )
                        if not next_url:
                            _record_video_fallback("unsafe_video_redirect_target")
                            logger.warning("Unsafe video redirect target rejected: %s", current_url[:90])
                            return None
                        current_url = next_url
                        continue

                    if resp.status != 200:
                        _record_video_fallback(f"video_download_http_{resp.status}")
                        logger.warning("Video download returned HTTP %d: %s", resp.status, current_url[:90])
                        return None

                    content_type = (resp.headers.get("Content-Type") or "").lower()
                    if content_type.startswith("text/html"):
                        _record_video_fallback(f"video_download_html_response:{content_type[:40]}")
                        logger.warning(
                            "Video download returned HTML instead of media (%s): %s",
                            content_type[:40],
                            current_url[:90],
                        )
                        return None

                    content_length = resp.headers.get("Content-Length")
                    if content_length and content_length.strip().isdigit():
                        declared_size = int(content_length.strip())
                        if declared_size > max_bytes:
                            _record_video_fallback(f"video_content_length_exceeded:{declared_size}>{max_bytes}")
                            logger.warning(
                                "Video Content-Length (%d bytes) exceeds %d byte cap; aborting download.",
                                declared_size,
                                max_bytes,
                            )
                            return None

                    raw_path = await asyncio.to_thread(
                        _create_temp_path, "kgn_raw_video_", _guess_video_suffix(current_url)
                    )

                    downloaded = 0
                    with open(raw_path, "wb") as out_file:
                        async for chunk in resp.content.iter_chunked(_DOWNLOAD_CHUNK_BYTES):
                            if not chunk:
                                continue
                            downloaded += len(chunk)
                            if downloaded > max_bytes:
                                _record_video_fallback(f"video_stream_exceeded_limit:{downloaded}>{max_bytes}")
                                logger.warning(
                                    "Streamed video exceeded %d byte limit (%d bytes); aborting.",
                                    max_bytes,
                                    downloaded,
                                )
                                out_file.close()
                                cleanup_video_file(raw_path)
                                return None
                            out_file.write(chunk)

                    if downloaded == 0:
                        _record_video_fallback("video_download_empty_0_bytes")
                        logger.warning("Downloaded video is empty (0 bytes): %s", current_url[:90])
                        cleanup_video_file(raw_path)
                        return None

                    return raw_path
            _record_video_fallback("video_download_redirect_loop_exhausted")
            return None

    except asyncio.TimeoutError:
        _record_video_fallback(f"video_download_timeout:{timeout_sec}s")
        logger.warning("Video download timed out after %ss: %s", timeout_sec, video_url[:90])
        cleanup_video_file(raw_path)
        return None
    except Exception as exc:
        _record_video_fallback(f"video_download_error:{type(exc).__name__}:{str(exc)[:120]}")
        logger.warning("Video download failed (%s): %s", video_url[:90], str(exc)[:180])
        cleanup_video_file(raw_path)
        return None


async def download_and_brand_video(
    video_url: str,
    max_download_mb: int = DEFAULT_MAX_DOWNLOAD_MB,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    *,
    is_official_media: Optional[bool] = None,
    text_hint: str = "",
    check_watermarks: Optional[bool] = None,
) -> Optional[str]:
    """
    Download `video_url` asynchronously, enforce tiered official-vs-unofficial corner
    watermark policy when enabled, overlay the KGN logo cleanly on an unoccupied corner,
    verify the branded output is <= 48 MB, and return the temp file path (or None).
    Raises `WatermarkRejectedError` when an unofficial/reposted video carries a watermark.
    """
    _LAST_VIDEO_FALLBACK_CTX.set(None)
    from sources.telethon_client import (
        download_telethon_video_to_temp,
        get_max_telethon_video_bytes,
        is_telethon_video_url,
        parse_telethon_video_url,
    )

    is_telethon = is_telethon_video_url(video_url)
    if is_telethon:
        if parse_telethon_video_url(video_url) is None:
            _record_video_fallback("invalid_telethon_video_url")
            logger.warning("Invalid Telethon video URL skipped: %s", str(video_url)[:80])
            return None
    elif not is_safe_public_url(video_url):
        _record_video_fallback("unsafe_video_url")
        logger.warning("Invalid or unsafe video URL skipped: %s", str(video_url)[:80])
        return None

    ctx = _WATERMARK_POLICY_CTX.get() or {}
    eff_official = (
        bool(is_official_media)
        if is_official_media is not None
        else bool(ctx.get("is_official_media", True))
    )
    eff_hint = text_hint or str(ctx.get("text_hint", "") or "")
    eff_check = (
        bool(check_watermarks)
        if check_watermarks is not None
        else bool(ctx.get("check_watermarks", False))
    )

    allow_wm = bool(getattr(config, "ALLOW_WATERMARKED_MEDIA", True))

    # Reject obvious third-party repost watermarks only when watermark blocking is explicitly enabled
    if eff_check and has_third_party_repost_marker(eff_hint):
        if allow_wm:
            logger.debug("Watermark marker detected (%s) but ALLOW_WATERMARKED_MEDIA=True; proceeding.", video_url[:90])
        else:
            _record_video_fallback("unofficial_third_party_watermark")
            raise WatermarkRejectedError("unofficial_third_party_watermark")

    fallback_to_original = bool(ctx.get("fallback_to_original", False))
    brand_enabled = bool(getattr(config, "BRAND_VIDEO_WATERMARK", True))

    ffmpeg_bin = resolve_ffmpeg_binary()
    logo_path = resolve_logo_path()
    if not is_telethon and not fallback_to_original:
        if not ffmpeg_bin:
            _record_video_fallback("ffmpeg_not_found_on_path")
            logger.warning("ffmpeg not found on PATH or via imageio-ffmpeg; skipping video branding and falling back to card.")
            return None
        if logo_path is None:
            _record_video_fallback("kgn_logo_asset_missing")
            logger.warning("KGN logo asset (assets/logo.png) not found; skipping video branding.")
            return None

    if is_telethon:
        tg_cap_bytes = min(MAX_TELEGRAM_VIDEO_BYTES, get_max_telethon_video_bytes())
        raw_path, tg_err = await download_telethon_video_to_temp(
            video_url.strip(),
            allow_compressible=True,
            timeout_sec=float(timeout_sec),
        )
        if raw_path is None:
            reason = tg_err or "telethon_download_failed"
            _record_video_fallback(reason)
            logger.warning("Telethon lazy video download failed (%s): %s", video_url[:90], reason)
            return None

        # Compress 48–100 MB HD Telethon videos cleanly down below TG_MAX_VIDEO_MB (48 MB)
        raw_size = raw_path.stat().st_size if raw_path.exists() else 0
        if raw_size > tg_cap_bytes:
            logger.info(
                "Compressing oversized Telethon video (%.1f MB > %.0f MB) with ffmpeg -crf 28 -preset ultrafast: %s",
                raw_size / (1024 * 1024),
                tg_cap_bytes / (1024 * 1024),
                video_url[:90],
            )
            compressed_path = await compress_video_ultrafast_for_telegram(
                raw_path,
                target_max_bytes=tg_cap_bytes,
                timeout_sec=float(timeout_sec),
            )
            cleanup_video_file(raw_path)
            if compressed_path is None or not compressed_path.exists() or compressed_path.stat().st_size > tg_cap_bytes:
                cleanup_video_file(compressed_path)
                _record_video_fallback(f"telethon_video_compression_failed:{raw_size}>{tg_cap_bytes}")
                logger.warning(
                    "Failed to compress oversized Telethon video (%.1f MB) below %.0f MB: %s",
                    raw_size / (1024 * 1024),
                    tg_cap_bytes / (1024 * 1024),
                    video_url[:90],
                )
                return None
            logger.info(
                "Compressed Telethon video %.1f MB -> %.1f MB (%s).",
                raw_size / (1024 * 1024),
                compressed_path.stat().st_size / (1024 * 1024),
                video_url[:90],
            )
            raw_path = compressed_path
    else:
        max_bytes = max(1, int(max_download_mb)) * 1024 * 1024
        raw_path = await _download_video_to_temp(
            video_url.strip(), max_bytes=max_bytes, timeout_sec=float(timeout_sec)
        )
        if raw_path is None:
            if not get_last_video_fallback_info():
                _record_video_fallback("video_download_failed")
            return None

    # When publisher enables graceful watermark fallback (or for Telethon when ffmpeg/branding is off/missing),
    # apply subtle fast branding and NEVER drop the downloaded video if ffmpeg fails or is unavailable.
    if fallback_to_original or (is_telethon and (not brand_enabled or not ffmpeg_bin or logo_path is None)):
        keep_raw_as_result = False
        try:
            placement_corner = "top_right"
            if eff_check:
                report = await detect_video_watermarks(raw_path, text_hint=eff_hint)
                if allow_wm:
                    if report.occupied_corners:
                        placement_corner = choose_kgn_corner(report.occupied_corners)
                else:
                    if report.has_third_party_repost_marker:
                        raise WatermarkRejectedError("unofficial_third_party_watermark")
                    if not eff_official:
                        if bool(getattr(config, "X_REQUIRE_CLEAN_NO_LOGO_FOR_UNOFFICIAL", True)) and report.has_watermark:
                            raise WatermarkRejectedError(f"unofficial_third_party_watermark ({report.reason})")
                    elif report.occupied_corners:
                        placement_corner = choose_kgn_corner(report.occupied_corners)

            if not brand_enabled:
                if raw_path.exists() and 0 < raw_path.stat().st_size <= MAX_TELEGRAM_VIDEO_BYTES:
                    keep_raw_as_result = True
                    return str(raw_path)
                _record_video_fallback("raw_video_exceeds_telegram_limit")
                return None

            final_path, was_branded = await apply_brand_watermark(
                raw_path,
                timeout_sec=min(float(timeout_sec), 45.0),
                logo_path=logo_path,
                corner=placement_corner,
            )
            if was_branded:
                return final_path
            # Graceful fallback to original downloaded video
            if raw_path.exists() and 0 < raw_path.stat().st_size <= MAX_TELEGRAM_VIDEO_BYTES:
                keep_raw_as_result = True
                return str(raw_path)
            _record_video_fallback("raw_video_exceeds_telegram_limit")
            return None
        finally:
            if not keep_raw_as_result:
                cleanup_video_file(raw_path)

    output_path: Optional[Path] = None
    proc: Optional[asyncio.subprocess.Process] = None
    try:
        placement_corner = "top_right"
        if eff_check:
            report = await detect_video_watermarks(raw_path, text_hint=eff_hint)
            if allow_wm:
                if report.has_watermark or report.has_third_party_repost_marker:
                    logger.debug(
                        "Video watermark detector noted (%s, corners=%s) with ALLOW_WATERMARKED_MEDIA=True: %s",
                        report.reason,
                        report.occupied_corners,
                        video_url[:90],
                    )
                if report.occupied_corners:
                    placement_corner = choose_kgn_corner(report.occupied_corners)
            else:
                if report.has_third_party_repost_marker:
                    raise WatermarkRejectedError("unofficial_third_party_watermark")
                if not eff_official:
                    if bool(getattr(config, "X_REQUIRE_CLEAN_NO_LOGO_FOR_UNOFFICIAL", True)) and report.has_watermark:
                        logger.info("Rejected watermarked unofficial video (%s): %s", report.reason, video_url[:90])
                        raise WatermarkRejectedError(f"unofficial_third_party_watermark ({report.reason})")
                else:
                    if report.has_watermark and not bool(getattr(config, "X_ALLOW_OFFICIAL_MEDIA_LOGO", True)):
                        raise WatermarkRejectedError("official_logo_disallowed")
                    if report.occupied_corners:
                        placement_corner = choose_kgn_corner(report.occupied_corners)
                        logger.info(
                            "Official channel bug detected in %s; placing KGN logo at '%s'.",
                            report.occupied_corners,
                            placement_corner,
                        )

        output_path = await asyncio.to_thread(_create_temp_path, "kgn_branded_", ".mp4")
        probed_dims = await asyncio.to_thread(_probe_video_display_dimensions, raw_path)
        logo_size = compute_square_logo_size(*probed_dims) if probed_dims else None
        cmd = build_ffmpeg_watermark_command(
            input_path=raw_path,
            logo_path=logo_path,
            output_path=output_path,
            ffmpeg_bin=ffmpeg_bin,
            corner=placement_corner,
            logo_size=logo_size,
        )
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=float(timeout_sec))

        if proc.returncode != 0:
            err_msg = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()
            _record_video_fallback(f"ffmpeg_exit_{proc.returncode}:{(err_msg or 'unknown')[:160]}")
            logger.warning(
                "FFmpeg branding failed (exit=%s, url=%s): %s",
                proc.returncode,
                video_url[:90],
                err_msg[:220] or "unknown error",
            )
            cleanup_video_file(output_path)
            return None

        if not output_path.exists():
            _record_video_fallback("ffmpeg_produced_no_output_file")
            logger.warning("FFmpeg produced no output file (%s).", video_url[:90])
            return None

        out_size = output_path.stat().st_size
        if out_size <= 0:
            _record_video_fallback("branded_video_output_empty_0_bytes")
            logger.warning("Branded video output is empty (0 bytes, url=%s); falling back.", video_url[:90])
            cleanup_video_file(output_path)
            return None
        if out_size > MAX_TELEGRAM_VIDEO_BYTES:
            # Attempt a clean FFmpeg compression pass if output is a real probed video
            probe = await probe_video_file(output_path)
            if probe.valid and probe.duration > 0:
                compressed = await compress_video_for_telegram(
                    output_path,
                    probe.duration,
                    target_max_bytes=int(MAX_TELEGRAM_VIDEO_BYTES * 0.90),
                    timeout_sec=float(timeout_sec),
                )
                cleanup_video_file(output_path)
                if compressed is not None and compressed.stat().st_size <= MAX_TELEGRAM_VIDEO_BYTES:
                    output_path = compressed
                    return str(output_path)
                cleanup_video_file(compressed)
            _record_video_fallback(f"branded_video_exceeds_telegram_limit:{out_size}>{MAX_TELEGRAM_VIDEO_BYTES}")
            logger.warning(
                "Branded video size (%d bytes) exceeds %d byte Telegram limit (%s); falling back.",
                out_size,
                MAX_TELEGRAM_VIDEO_BYTES,
                video_url[:90],
            )
            cleanup_video_file(output_path)
            return None

        return str(output_path)

    except asyncio.TimeoutError:
        _record_video_fallback(f"ffmpeg_branding_timeout:{timeout_sec}s")
        logger.warning("FFmpeg video branding timed out after %ss (%s).", timeout_sec, video_url[:90])
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
        cleanup_video_file(output_path)
        return None
    except WatermarkRejectedError:
        cleanup_video_file(output_path)
        raise
    except Exception as exc:
        _record_video_fallback(f"video_branding_error:{type(exc).__name__}:{str(exc)[:140]}")
        logger.warning("Video branding error (%s): %s", video_url[:90], str(exc)[:200])
        cleanup_video_file(output_path)
        return None
    finally:
        cleanup_video_file(raw_path)
