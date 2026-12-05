"""
Kurdish Global News Bot — Hardened Async 3-Tier X (Twitter) Video Extractor

Reliably extracts and validates MP4 videos from X/Twitter status links using a
3-tier fallback chain that never blocks the asyncio event loop:
  - URL Normalization: Supports x.com, twitter.com, mobile.twitter.com, fxtwitter.com,
    vxtwitter.com, fixupx.com, and safely resolves t.co redirects to extract (username, tweet_id).
  - Strategy 1 (Primary - yt-dlp): Runs yt-dlp Python API inside `asyncio.to_thread`
    with optional `X_COOKIES_PATH` (Netscape cookies) and `X_PROXY_URL`, selecting
    best MP4 <= 720p with strict socket/download timeouts.
  - Strategy 2 (Fallback - FxTwitter / VxTwitter JSON API): Queries
    `api.fxtwitter.com` (falling back to `api.vxtwitter.com`) via `httpx`.
  - Strategy 3 (Fallback - X Syndication API): Queries
    `https://cdn.syndication.twimg.com/tweet-result?id={tweet_id}` and selects the
    highest-bitrate `video/mp4` variant under 45 MB.
  - Media Validation & Telegram Compliance: Validates every downloaded file with
    `ffprobe` (valid video stream, duration > 0, file size < 48 MB), compressing via
    FFmpeg when oversized, and gracefully returning thumbnail metadata when a tweet
    is a photo/GIF or all video strategies fail.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import importlib
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

import config
from core.url_security import (
    is_redirect_status,
    is_safe_public_url,
    resolve_safe_redirect_url,
)

logger = logging.getLogger("processing.x_video_extractor")

YTDLP_FORMAT_SELECTOR = (
    "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/"
    "best[ext=mp4][height<=720]/best"
)
TELEGRAM_MAX_VIDEO_BYTES = 48 * 1024 * 1024
SYNDICATION_MAX_VARIANT_BYTES = 45 * 1024 * 1024
_MAX_TCO_REDIRECTS = 5
_STREAM_CHUNK_BYTES = 64 * 1024

_X_STATUS_HOSTS: frozenset[str] = frozenset({
    "x.com",
    "www.x.com",
    "mobile.x.com",
    "twitter.com",
    "www.twitter.com",
    "mobile.twitter.com",
    "fxtwitter.com",
    "www.fxtwitter.com",
    "vxtwitter.com",
    "www.vxtwitter.com",
    "fixupx.com",
    "www.fixupx.com",
    "twittpr.com",
})

_X_STATUS_PATH_RE = re.compile(
    r"^/(?:i/(?:web/)?status|(?P<user>[A-Za-z0-9_]{1,30})/status(?:es)?)/(?P<tweet_id>\d+)(?:/.*)?$",
    re.IGNORECASE,
)

_DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}


@dataclass(frozen=True)
class ParsedTweetURL:
    """Normalized X/Twitter status metadata."""

    username: str
    tweet_id: str
    canonical_url: str


@dataclass(frozen=True)
class VideoProbeResult:
    """Validated ffprobe metadata for a downloaded video file."""

    valid: bool
    width: int = 0
    height: int = 0
    duration: float = 0.0
    file_size_bytes: int = 0
    codec_name: str = ""
    reason: str = ""


@dataclass
class XVideoExtractionResult:
    """Outcome of the 3-tier X video extraction pipeline."""

    success: bool
    local_video_path: Optional[Path] = None
    direct_video_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    media_type: str = "unknown"  # video | photo | gif | none | unknown
    strategy: str = ""
    failure_reason: str = ""
    duration_sec: float = 0.0
    width: int = 0
    height: int = 0
    file_size_bytes: int = 0


def is_x_status_or_short_url(url: str) -> bool:
    """Return True if `url` is an X/Twitter/Fx/Vx status URL or `t.co` short link."""
    if not url or not isinstance(url, str):
        return False
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if host == "t.co" and parsed.path.strip("/"):
        return True
    if host in _X_STATUS_HOSTS and _X_STATUS_PATH_RE.match(parsed.path or ""):
        return True
    return False


def parse_x_status_url(url: str) -> Optional[ParsedTweetURL]:
    """
    Synchronously parse `x.com`, `twitter.com`, `mobile.twitter.com`, `fxtwitter.com`,
    `vxtwitter.com`, and `fixupx.com` status URLs into `(username, tweet_id, canonical_url)`.
    """
    if not url or not isinstance(url, str):
        return None
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return None
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower().rstrip(".")
    if host not in _X_STATUS_HOSTS:
        return None
    m = _X_STATUS_PATH_RE.match(parsed.path or "")
    if not m:
        return None
    username = (m.group("user") or "i").strip()
    tweet_id = m.group("tweet_id").strip()
    if not tweet_id.isdigit():
        return None
    canonical = (
        f"https://x.com/{username}/status/{tweet_id}"
        if username.lower() != "i"
        else f"https://x.com/i/status/{tweet_id}"
    )
    return ParsedTweetURL(username=username, tweet_id=tweet_id, canonical_url=canonical)


async def resolve_tco_url(
    url: str,
    *,
    client: Optional[httpx.AsyncClient] = None,
    timeout_sec: float = 10.0,
    proxy_url: Optional[str] = None,
) -> Optional[str]:
    """Resolve `t.co` short URLs cleanly with SSRF-safe hop-by-hop redirect validation."""
    current = (url or "").strip()
    if not is_safe_public_url(current):
        return None

    owns_client = client is None
    if client is None:
        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(timeout_sec),
            "headers": _DEFAULT_HEADERS,
            "follow_redirects": False,
        }
        if proxy_url:
            client_kwargs["proxy"] = proxy_url
        client = httpx.AsyncClient(**client_kwargs)

    try:
        for _ in range(_MAX_TCO_REDIRECTS):
            if not is_safe_public_url(current):
                return None
            resp = await client.get(current, follow_redirects=False)
            if is_redirect_status(resp.status_code):
                next_url = resolve_safe_redirect_url(current, resp.headers.get("location"))
                if not next_url:
                    return None
                current = next_url
                if parse_x_status_url(current) is not None:
                    return current
                continue
            return current
        return current
    except Exception as exc:
        logger.debug("t.co redirect resolution failed for %s: %s", url[:80], exc)
        return None
    finally:
        if owns_client:
            await client.aclose()


async def normalize_x_status_url(
    url: str,
    *,
    client: Optional[httpx.AsyncClient] = None,
    timeout_sec: float = 10.0,
    proxy_url: Optional[str] = None,
) -> Optional[ParsedTweetURL]:
    """Normalize any supported X/Twitter/mirror URL (resolving `t.co` redirects when needed)."""
    if not url or not isinstance(url, str):
        return None
    direct = parse_x_status_url(url)
    if direct is not None:
        return direct

    try:
        host = (urlparse(url.strip()).hostname or "").lower().rstrip(".")
    except Exception:
        return None
    if host == "t.co":
        resolved = await resolve_tco_url(
            url, client=client, timeout_sec=timeout_sec, proxy_url=proxy_url
        )
        if resolved:
            return parse_x_status_url(resolved)
    return None


def _safe_unlink(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except Exception:
        pass


def _probe_video_file_sync(
    video_path: Path,
    timeout_sec: float = 15.0,
) -> VideoProbeResult:
    """Validate a downloaded video with `ffprobe` (stream presence, duration > 0, size)."""
    if not video_path.exists():
        return VideoProbeResult(valid=False, reason="file_not_found")
    file_size = video_path.stat().st_size
    if file_size <= 0:
        return VideoProbeResult(valid=False, file_size_bytes=0, reason="empty_file")

    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return VideoProbeResult(
            valid=False,
            file_size_bytes=file_size,
            reason="ffprobe_not_available",
        )

    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-print_format",
                "json",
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
            return VideoProbeResult(
                valid=False,
                file_size_bytes=file_size,
                reason=f"ffprobe_failed:{(proc.stderr or '')[:120]}",
            )
        payload = json.loads(proc.stdout)
        streams = payload.get("streams") or []
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if v_stream is None:
            return VideoProbeResult(
                valid=False,
                file_size_bytes=file_size,
                reason="no_video_stream",
            )
        width = int(v_stream.get("width") or 0)
        height = int(v_stream.get("height") or 0)
        if width <= 0 or height <= 0:
            return VideoProbeResult(
                valid=False,
                file_size_bytes=file_size,
                reason="invalid_video_dimensions",
            )

        dur_raw = v_stream.get("duration") or (payload.get("format") or {}).get("duration") or "0"
        try:
            duration = float(dur_raw)
        except (TypeError, ValueError):
            duration = 0.0
        if duration <= 0.0:
            return VideoProbeResult(
                valid=False,
                width=width,
                height=height,
                duration=duration,
                file_size_bytes=file_size,
                reason="zero_or_invalid_duration",
            )

        return VideoProbeResult(
            valid=True,
            width=width,
            height=height,
            duration=duration,
            file_size_bytes=file_size,
            codec_name=str(v_stream.get("codec_name") or ""),
        )
    except Exception as exc:
        return VideoProbeResult(
            valid=False,
            file_size_bytes=file_size,
            reason=f"ffprobe_error:{exc}",
        )


async def probe_video_file(video_path: Path, timeout_sec: float = 15.0) -> VideoProbeResult:
    """Async wrapper around `ffprobe` validation."""
    return await asyncio.to_thread(_probe_video_file_sync, video_path, timeout_sec)


async def compress_video_for_telegram(
    input_path: Path,
    duration_sec: float,
    *,
    target_max_bytes: int = 44 * 1024 * 1024,
    timeout_sec: float = 90.0,
) -> Optional[Path]:
    """
    Re-encode an oversized video (>48 MB) to fit cleanly under Telegram's 48 MB limit
    with normalized square pixels (`setsar=1`), `yuv420p`, `+faststart`, and <= 720p height.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not input_path.exists():
        return None

    dur = max(1.0, float(duration_sec or 1.0))
    audio_bps = 96_000
    total_bps = int((target_max_bytes * 8) / dur)
    video_bps = max(250_000, min(2_500_000, total_bps - audio_bps))

    with tempfile.NamedTemporaryFile(prefix="kgn_x_comp_", suffix=".mp4", delete=False) as tmp:
        out_path = Path(tmp.name)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vf",
        "scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1,scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-b:v",
        str(video_bps),
        "-maxrate",
        str(int(video_bps * 1.25)),
        "-bufsize",
        str(int(video_bps * 2.0)),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        str(out_path),
    ]
    proc: Optional[asyncio.subprocess.Process] = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size <= 0:
            _safe_unlink(out_path)
            return None
        return out_path
    except Exception:
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
        _safe_unlink(out_path)
        return None


async def validate_and_comply_telegram_video(
    video_path: Path,
    *,
    max_bytes: int = TELEGRAM_MAX_VIDEO_BYTES,
    timeout_sec: float = 90.0,
) -> tuple[Optional[Path], VideoProbeResult]:
    """
    Validate `video_path` via `ffprobe` (video stream, duration > 0) and enforce `< max_bytes`.
    If the file exceeds `max_bytes`, compresses it once via FFmpeg and re-probes.
    Cleans up invalid or superseded temp files.
    """
    probe = await probe_video_file(video_path)
    if not probe.valid:
        _safe_unlink(video_path)
        return None, probe

    if probe.file_size_bytes < max_bytes:
        return video_path, probe

    logger.info(
        "X video is %.1f MB (>= %.1f MB Telegram cap); compressing cleanly...",
        probe.file_size_bytes / (1024 * 1024),
        max_bytes / (1024 * 1024),
    )
    compressed = await compress_video_for_telegram(
        video_path,
        probe.duration,
        target_max_bytes=int(max_bytes * 0.90),
        timeout_sec=timeout_sec,
    )
    _safe_unlink(video_path)
    if compressed is None:
        return None, VideoProbeResult(
            valid=False,
            width=probe.width,
            height=probe.height,
            duration=probe.duration,
            file_size_bytes=probe.file_size_bytes,
            reason="oversized_compression_failed",
        )

    comp_probe = await probe_video_file(compressed)
    if not comp_probe.valid or comp_probe.file_size_bytes >= max_bytes:
        _safe_unlink(compressed)
        return None, VideoProbeResult(
            valid=False,
            width=comp_probe.width,
            height=comp_probe.height,
            duration=comp_probe.duration,
            file_size_bytes=comp_probe.file_size_bytes,
            reason="oversized_after_compression" if comp_probe.valid else comp_probe.reason,
        )
    return compressed, comp_probe


async def _stream_download_mp4(
    media_url: str,
    *,
    client: httpx.AsyncClient,
    max_bytes: int = TELEGRAM_MAX_VIDEO_BYTES,
    timeout_sec: float = 30.0,
) -> Optional[Path]:
    """Stream-download a direct MP4 URL to a temporary file with SSRF + size guards."""
    if not is_safe_public_url(media_url):
        logger.warning("Rejected unsafe X media URL: %s", str(media_url)[:90])
        return None

    tmp_path: Optional[Path] = None
    try:
        current = media_url.strip()
        for _ in range(5):
            if not is_safe_public_url(current):
                return None
            async with client.stream(
                "GET",
                current,
                follow_redirects=False,
                timeout=httpx.Timeout(timeout_sec),
            ) as resp:
                if is_redirect_status(resp.status_code):
                    next_url = resolve_safe_redirect_url(current, resp.headers.get("location"))
                    if not next_url:
                        return None
                    current = next_url
                    continue
                if resp.status_code != 200:
                    logger.debug("Direct MP4 download HTTP %d for %s", resp.status_code, current[:90])
                    return None

                cl_hdr = resp.headers.get("content-length")
                if cl_hdr and cl_hdr.strip().isdigit() and int(cl_hdr.strip()) > max_bytes * 2:
                    # Reject extreme multi-hundred-MB streams before downloading
                    logger.warning("X MP4 Content-Length (%s bytes) far exceeds Telegram limit.", cl_hdr)
                    return None

                with tempfile.NamedTemporaryFile(prefix="kgn_x_dl_", suffix=".mp4", delete=False) as tf:
                    tmp_path = Path(tf.name)

                total = 0
                with open(tmp_path, "wb") as fh:
                    async for chunk in resp.aiter_bytes(_STREAM_CHUNK_BYTES):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_bytes * 2:
                            fh.close()
                            _safe_unlink(tmp_path)
                            return None
                        fh.write(chunk)

                if total <= 0:
                    _safe_unlink(tmp_path)
                    return None
                return tmp_path
        return None
    except Exception as exc:
        logger.debug("Direct MP4 download failed (%s): %s", media_url[:80], exc)
        _safe_unlink(tmp_path)
        return None


def _select_best_mp4_variant(
    variants: list[dict[str, Any]],
    *,
    duration_ms: float = 0.0,
    max_bytes: int = SYNDICATION_MAX_VARIANT_BYTES,
) -> Optional[str]:
    """
    Select the highest-bitrate `video/mp4` variant estimated under `max_bytes` (45 MB).
    Falls back to the lowest-bitrate MP4 variant if every bitrate estimate exceeds `max_bytes`.
    """
    mp4s: list[tuple[int, int, str]] = []  # (estimated_bytes, bitrate, url)
    for var in variants:
        if not isinstance(var, dict):
            continue
        ctype = str(var.get("content_type") or var.get("type") or "").lower()
        vurl = str(var.get("url") or "").strip()
        if not vurl or not is_safe_public_url(vurl):
            continue
        if ctype and "mp4" not in ctype:
            continue
        if not ctype and ".mp4" not in vurl.lower():
            continue
        bitrate = int(var.get("bitrate") or var.get("bit_rate") or 0)
        est_bytes = int((bitrate * (duration_ms / 1000.0)) / 8.0) if (bitrate > 0 and duration_ms > 0) else 0
        mp4s.append((est_bytes, bitrate, vurl))

    if not mp4s:
        return None

    within_cap = [item for item in mp4s if item[0] == 0 or item[0] <= max_bytes]
    if within_cap:
        within_cap.sort(key=lambda item: item[1], reverse=True)
        return within_cap[0][2]

    # Every variant exceeded estimate -> pick smallest bitrate so FFmpeg compression has best chance
    mp4s.sort(key=lambda item: item[1])
    return mp4s[0][2]


class XVideoExtractor:
    """
    Hardened async 3-tier X/Twitter video extractor:
      1. `yt-dlp` via Python API in `asyncio.to_thread`
      2. FxTwitter / VxTwitter JSON API via `httpx`
      3. X Syndication API (`cdn.syndication.twimg.com/tweet-result`) via `httpx`
    """

    def __init__(
        self,
        *,
        cookies_path: Optional[str] = None,
        proxy_url: Optional[str] = None,
        timeout_sec: Optional[float] = None,
        max_bytes: int = TELEGRAM_MAX_VIDEO_BYTES,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._cookies_path: str = (
            getattr(config, "X_COOKIES_PATH", "") if cookies_path is None else cookies_path
        ).strip()
        self._proxy_url: str = (
            getattr(config, "X_PROXY_URL", "") if proxy_url is None else proxy_url
        ).strip()
        self._timeout_sec: float = max(
            5.0,
            float(
                getattr(config, "X_VIDEO_DOWNLOAD_TIMEOUT_S", 30.0)
                if timeout_sec is None
                else timeout_sec
            ),
        )
        self._max_bytes: int = max(1 * 1024 * 1024, int(max_bytes))
        self._http_client = http_client

    def _build_http_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._http_client is not None:
            return self._http_client, False
        kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(self._timeout_sec),
            "headers": _DEFAULT_HEADERS,
            "follow_redirects": True,
        }
        if self._proxy_url:
            kwargs["proxy"] = self._proxy_url
        return httpx.AsyncClient(**kwargs), True

    # ── Strategy 1: yt-dlp (Python API in asyncio.to_thread) ──────────────

    def _run_ytdlp_sync(self, canonical_url: str, out_dir: Path) -> tuple[Optional[Path], dict[str, Any], str]:
        try:
            yt_dlp = importlib.import_module("yt_dlp")
        except ImportError:
            return None, {}, "yt_dlp_not_installed"

        out_template = str(out_dir / "%(id)s.%(ext)s")
        ydl_opts: dict[str, Any] = {
            "format": YTDLP_FORMAT_SELECTOR,
            "merge_output_format": "mp4",
            "outtmpl": out_template,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": min(15.0, self._timeout_sec),
            "retries": 1,
            "fragment_retries": 1,
            "max_filesize": self._max_bytes * 2,
        }
        if self._cookies_path and Path(self._cookies_path).is_file():
            ydl_opts["cookiefile"] = self._cookies_path
        if self._proxy_url:
            ydl_opts["proxy"] = self._proxy_url

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(canonical_url, download=True) or {}
                if not isinstance(info, dict):
                    return None, {}, "yt_dlp_empty_info"
                # Handle playlist-like multi-media entries (pick first video entry)
                if info.get("entries"):
                    entries = [e for e in info["entries"] if isinstance(e, dict)]
                    info = entries[0] if entries else {}

                filename = ydl.prepare_filename(info) if info else ""
                candidates = []
                if filename:
                    p = Path(filename)
                    candidates.extend([p, p.with_suffix(".mp4")])
                candidates.extend(sorted(out_dir.glob("*.mp4")))
                candidates.extend(sorted(out_dir.glob("*")))
                for cand in candidates:
                    if cand.is_file() and cand.stat().st_size > 0 and cand.suffix.lower() not in (".part", ".ytdl", ".json"):
                        return cand, info, ""
                return None, info, "yt_dlp_no_output_file"
        except Exception as exc:
            return None, {}, f"yt_dlp_error:{str(exc)[:180]}"

    async def _strategy_ytdlp(self, parsed: ParsedTweetURL) -> XVideoExtractionResult:
        work_dir = Path(tempfile.mkdtemp(prefix="kgn_ytdlp_"))
        try:
            dl_path, info, err = await asyncio.wait_for(
                asyncio.to_thread(self._run_ytdlp_sync, parsed.canonical_url, work_dir),
                timeout=self._timeout_sec + 5.0,
            )
            thumb = str(info.get("thumbnail") or "").strip() or None
            if dl_path is None:
                return XVideoExtractionResult(
                    success=False,
                    thumbnail_url=thumb,
                    strategy="yt-dlp",
                    failure_reason=err or "yt_dlp_failed",
                )

            # Move out of work_dir into a standalone temp file so work_dir can be deleted cleanly
            with tempfile.NamedTemporaryFile(prefix="kgn_x_ytdlp_", suffix=dl_path.suffix or ".mp4", delete=False) as tf:
                staged = Path(tf.name)
            shutil.move(str(dl_path), str(staged))

            valid_path, probe = await validate_and_comply_telegram_video(
                staged, max_bytes=self._max_bytes, timeout_sec=max(45.0, self._timeout_sec)
            )
            if valid_path is None:
                return XVideoExtractionResult(
                    success=False,
                    thumbnail_url=thumb,
                    strategy="yt-dlp",
                    failure_reason=probe.reason or "yt_dlp_validation_failed",
                )

            return XVideoExtractionResult(
                success=True,
                local_video_path=valid_path,
                direct_video_url=str(info.get("url") or "").strip() or None,
                thumbnail_url=thumb,
                media_type="video",
                strategy="yt-dlp",
                duration_sec=probe.duration,
                width=probe.width,
                height=probe.height,
                file_size_bytes=probe.file_size_bytes,
            )
        except asyncio.TimeoutError:
            return XVideoExtractionResult(
                success=False,
                strategy="yt-dlp",
                failure_reason=f"yt_dlp_timeout_after_{self._timeout_sec:.0f}s",
            )
        except Exception as exc:
            return XVideoExtractionResult(
                success=False,
                strategy="yt-dlp",
                failure_reason=f"yt_dlp_exception:{str(exc)[:140]}",
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    # ── Strategy 2: FxTwitter / VxTwitter JSON API via httpx ──────────────

    @staticmethod
    def _parse_fx_vx_payload(
        data: dict[str, Any],
    ) -> tuple[Optional[str], Optional[str], str]:
        """Return `(direct_mp4_url, thumbnail_url, media_type)` from FxTwitter or VxTwitter JSON."""
        # FxTwitter schema: {"tweet": {"media": {"videos": [...], "photos": [...], "all": [...]}}}
        tweet = data.get("tweet")
        if isinstance(tweet, dict):
            media = tweet.get("media") or {}
            if isinstance(media, dict):
                videos = media.get("videos") or []
                if isinstance(videos, list) and videos:
                    first_vid = videos[0] if isinstance(videos[0], dict) else {}
                    vtype = str(first_vid.get("type") or "video").lower()
                    thumb = str(first_vid.get("thumbnail_url") or "").strip() or None
                    if vtype == "gif":
                        return None, thumb, "gif"
                    variants = first_vid.get("variants") or []
                    dur_ms = float(first_vid.get("duration") or 0.0) * 1000.0
                    best = _select_best_mp4_variant(variants, duration_ms=dur_ms)
                    if not best:
                        cand_url = str(first_vid.get("url") or "").strip()
                        if cand_url and is_safe_public_url(cand_url):
                            best = cand_url
                    return best, thumb, "video"
                photos = media.get("photos") or []
                if isinstance(photos, list) and photos:
                    first_ph = photos[0] if isinstance(photos[0], dict) else {}
                    thumb = str(first_ph.get("url") or "").strip() or None
                    return None, thumb, "photo"
            return None, None, "none"

        # VxTwitter schema: {"media_extended": [...], "mediaURLs": [...]}
        media_ext = data.get("media_extended")
        if isinstance(media_ext, list) and media_ext:
            first_thumb: Optional[str] = None
            for item in media_ext:
                if not isinstance(item, dict):
                    continue
                mtype = str(item.get("type") or "").lower()
                thumb = str(item.get("thumbnail_url") or item.get("url") or "").strip() or None
                if thumb and first_thumb is None:
                    first_thumb = thumb
                if mtype == "video":
                    vurl = str(item.get("url") or "").strip()
                    if vurl and is_safe_public_url(vurl):
                        return vurl, thumb, "video"
                elif mtype == "gif":
                    return None, thumb, "gif"
            return None, first_thumb, "photo"

        return None, None, "none"

    async def _strategy_fx_vx(
        self,
        parsed: ParsedTweetURL,
        client: httpx.AsyncClient,
    ) -> XVideoExtractionResult:
        endpoints = [
            ("fxtwitter", f"https://api.fxtwitter.com/{parsed.username}/status/{parsed.tweet_id}"),
            ("vxtwitter", f"https://api.vxtwitter.com/{parsed.username}/status/{parsed.tweet_id}"),
        ]
        last_reason = "fx_vx_no_video"
        best_thumb: Optional[str] = None
        detected_type = "unknown"

        for label, api_url in endpoints:
            try:
                resp = await client.get(api_url, timeout=httpx.Timeout(min(15.0, self._timeout_sec)))
                if resp.status_code != 200:
                    last_reason = f"{label}_http_{resp.status_code}"
                    continue
                payload = resp.json()
                if not isinstance(payload, dict):
                    last_reason = f"{label}_invalid_json"
                    continue
                mp4_url, thumb, media_type = self._parse_fx_vx_payload(payload)
                if thumb and not best_thumb:
                    best_thumb = thumb
                if media_type in ("photo", "gif"):
                    return XVideoExtractionResult(
                        success=False,
                        thumbnail_url=best_thumb,
                        media_type=media_type,
                        strategy=label,
                        failure_reason=f"tweet_is_{media_type}",
                    )
                detected_type = media_type
                if not mp4_url:
                    last_reason = f"{label}_no_mp4_url"
                    continue

                dl_path = await _stream_download_mp4(
                    mp4_url, client=client, max_bytes=self._max_bytes, timeout_sec=self._timeout_sec
                )
                if dl_path is None:
                    last_reason = f"{label}_download_failed"
                    continue

                valid_path, probe = await validate_and_comply_telegram_video(
                    dl_path, max_bytes=self._max_bytes, timeout_sec=max(45.0, self._timeout_sec)
                )
                if valid_path is None:
                    last_reason = f"{label}_{probe.reason or 'validation_failed'}"
                    continue

                return XVideoExtractionResult(
                    success=True,
                    local_video_path=valid_path,
                    direct_video_url=mp4_url,
                    thumbnail_url=best_thumb,
                    media_type="video",
                    strategy=label,
                    duration_sec=probe.duration,
                    width=probe.width,
                    height=probe.height,
                    file_size_bytes=probe.file_size_bytes,
                )
            except Exception as exc:
                last_reason = f"{label}_error:{str(exc)[:120]}"

        return XVideoExtractionResult(
            success=False,
            thumbnail_url=best_thumb,
            media_type=detected_type,
            strategy="fxtwitter/vxtwitter",
            failure_reason=last_reason,
        )

    # ── Strategy 3: X Syndication API via httpx ───────────────────────────

    @staticmethod
    def _parse_syndication_payload(
        data: dict[str, Any],
    ) -> tuple[Optional[str], Optional[str], str]:
        """Parse `mediaDetails` (or `video`) from `cdn.syndication.twimg.com/tweet-result`."""
        media_details = data.get("mediaDetails")
        if isinstance(media_details, list) and media_details:
            first_thumb: Optional[str] = None
            for item in media_details:
                if not isinstance(item, dict):
                    continue
                mtype = str(item.get("type") or "").lower()
                thumb = str(item.get("media_url_https") or "").strip() or None
                if thumb and first_thumb is None:
                    first_thumb = thumb
                if mtype == "animated_gif":
                    return None, thumb, "gif"
                if mtype == "video":
                    vinfo = item.get("video_info") or {}
                    dur_ms = float(vinfo.get("duration_millis") or 0.0)
                    variants = vinfo.get("variants") or []
                    best_mp4 = _select_best_mp4_variant(
                        variants,
                        duration_ms=dur_ms,
                        max_bytes=min(
                            SYNDICATION_MAX_VARIANT_BYTES,
                            int(getattr(config, "X_VIDEO_MAX_SIZE_MB", 45)) * 1024 * 1024,
                        ),
                    )
                    return best_mp4, thumb, "video"
            return None, first_thumb, "photo"

        # Alternate syndication top-level `video` object
        video_obj = data.get("video")
        if isinstance(video_obj, dict):
            thumb = str(video_obj.get("poster") or "").strip() or None
            variants = video_obj.get("variants") or []
            best_mp4 = _select_best_mp4_variant(
                variants,
                duration_ms=float(video_obj.get("durationMs") or 0.0),
                max_bytes=SYNDICATION_MAX_VARIANT_BYTES,
            )
            if best_mp4:
                return best_mp4, thumb, "video"

        return None, None, "none"

    async def _strategy_syndication(
        self,
        parsed: ParsedTweetURL,
        client: httpx.AsyncClient,
    ) -> XVideoExtractionResult:
        api_url = f"https://cdn.syndication.twimg.com/tweet-result?id={parsed.tweet_id}&token=x"
        try:
            resp = await client.get(api_url, timeout=httpx.Timeout(min(15.0, self._timeout_sec)))
            if resp.status_code != 200:
                return XVideoExtractionResult(
                    success=False,
                    strategy="syndication",
                    failure_reason=f"syndication_http_{resp.status_code}",
                )
            payload = resp.json()
            if not isinstance(payload, dict):
                return XVideoExtractionResult(
                    success=False,
                    strategy="syndication",
                    failure_reason="syndication_invalid_json",
                )
            mp4_url, thumb, media_type = self._parse_syndication_payload(payload)
            if media_type in ("photo", "gif"):
                return XVideoExtractionResult(
                    success=False,
                    thumbnail_url=thumb,
                    media_type=media_type,
                    strategy="syndication",
                    failure_reason=f"tweet_is_{media_type}",
                )
            if not mp4_url:
                return XVideoExtractionResult(
                    success=False,
                    thumbnail_url=thumb,
                    media_type=media_type,
                    strategy="syndication",
                    failure_reason="syndication_no_mp4_variant",
                )

            dl_path = await _stream_download_mp4(
                mp4_url, client=client, max_bytes=self._max_bytes, timeout_sec=self._timeout_sec
            )
            if dl_path is None:
                return XVideoExtractionResult(
                    success=False,
                    thumbnail_url=thumb,
                    media_type="video",
                    strategy="syndication",
                    failure_reason="syndication_download_failed",
                )

            valid_path, probe = await validate_and_comply_telegram_video(
                dl_path, max_bytes=self._max_bytes, timeout_sec=max(45.0, self._timeout_sec)
            )
            if valid_path is None:
                return XVideoExtractionResult(
                    success=False,
                    thumbnail_url=thumb,
                    media_type="video",
                    strategy="syndication",
                    failure_reason=f"syndication_{probe.reason or 'validation_failed'}",
                )

            return XVideoExtractionResult(
                success=True,
                local_video_path=valid_path,
                direct_video_url=mp4_url,
                thumbnail_url=thumb,
                media_type="video",
                strategy="syndication",
                duration_sec=probe.duration,
                width=probe.width,
                height=probe.height,
                file_size_bytes=probe.file_size_bytes,
            )
        except Exception as exc:
            return XVideoExtractionResult(
                success=False,
                strategy="syndication",
                failure_reason=f"syndication_error:{str(exc)[:120]}",
            )

    # ── Orchestrator: 3-tier fallback chain ───────────────────────────────

    async def extract_video(self, url: str) -> XVideoExtractionResult:
        """
        Normalize URL and run Strategy 1 (`yt-dlp`) -> Strategy 2 (`FxTwitter/VxTwitter`)
        -> Strategy 3 (`Syndication`). Always returns a structured `XVideoExtractionResult`
        with thumbnail fallback metadata and clear failure reasons on degradation.
        """
        client, owns_client = self._build_http_client()
        try:
            parsed = await normalize_x_status_url(
                url,
                client=client,
                timeout_sec=min(10.0, self._timeout_sec),
                proxy_url=self._proxy_url or None,
            )
            if parsed is None:
                return XVideoExtractionResult(
                    success=False,
                    failure_reason="invalid_or_unsupported_x_url",
                )

            reasons: list[str] = []
            best_thumb: Optional[str] = None

            # Strategy 1: yt-dlp (primary)
            res1 = await self._strategy_ytdlp(parsed)
            if res1.success:
                logger.info(
                    "X video extracted via yt-dlp (tweet=%s, %dx%d, %.1fs, %.1f MB)",
                    parsed.tweet_id,
                    res1.width,
                    res1.height,
                    res1.duration_sec,
                    res1.file_size_bytes / (1024 * 1024),
                )
                return res1
            if res1.thumbnail_url:
                best_thumb = res1.thumbnail_url
            reasons.append(f"yt-dlp:{res1.failure_reason}")
            logger.info(
                "X video Strategy 1 (yt-dlp) failed for tweet %s (%s); trying FxTwitter/VxTwitter...",
                parsed.tweet_id,
                res1.failure_reason,
            )

            # Strategy 2: FxTwitter / VxTwitter JSON API
            res2 = await self._strategy_fx_vx(parsed, client)
            if res2.success:
                logger.info(
                    "X video extracted via %s (tweet=%s, %dx%d, %.1fs, %.1f MB)",
                    res2.strategy,
                    parsed.tweet_id,
                    res2.width,
                    res2.height,
                    res2.duration_sec,
                    res2.file_size_bytes / (1024 * 1024),
                )
                return res2
            if res2.thumbnail_url and not best_thumb:
                best_thumb = res2.thumbnail_url
            if res2.media_type in ("photo", "gif"):
                logger.info(
                    "Tweet %s is a %s (not a video); degrading gracefully to image/thumbnail fallback.",
                    parsed.tweet_id,
                    res2.media_type,
                )
                return XVideoExtractionResult(
                    success=False,
                    thumbnail_url=best_thumb,
                    media_type=res2.media_type,
                    strategy=res2.strategy,
                    failure_reason=res2.failure_reason,
                )
            reasons.append(f"fx/vx:{res2.failure_reason}")
            logger.info(
                "X video Strategy 2 (Fx/VxTwitter) failed for tweet %s (%s); trying Syndication API...",
                parsed.tweet_id,
                res2.failure_reason,
            )

            # Strategy 3: X Syndication API
            res3 = await self._strategy_syndication(parsed, client)
            if res3.success:
                logger.info(
                    "X video extracted via syndication (tweet=%s, %dx%d, %.1fs, %.1f MB)",
                    parsed.tweet_id,
                    res3.width,
                    res3.height,
                    res3.duration_sec,
                    res3.file_size_bytes / (1024 * 1024),
                )
                return res3
            if res3.thumbnail_url and not best_thumb:
                best_thumb = res3.thumbnail_url
            reasons.append(f"syndication:{res3.failure_reason}")

            combined_reason = " | ".join(reasons)
            logger.warning(
                "All 3 X video extraction strategies failed for tweet %s (%s); falling back to thumbnail/image.",
                parsed.tweet_id,
                combined_reason,
            )
            return XVideoExtractionResult(
                success=False,
                thumbnail_url=best_thumb,
                media_type=res3.media_type if res3.media_type != "unknown" else "none",
                strategy="all_failed",
                failure_reason=combined_reason,
            )
        finally:
            if owns_client:
                await client.aclose()


async def extract_x_video(
    url: str,
    *,
    cookies_path: Optional[str] = None,
    proxy_url: Optional[str] = None,
    timeout_sec: Optional[float] = None,
    max_bytes: int = TELEGRAM_MAX_VIDEO_BYTES,
) -> XVideoExtractionResult:
    """Convenience entrypoint for the 3-tier async X video extractor."""
    extractor = XVideoExtractor(
        cookies_path=cookies_path,
        proxy_url=proxy_url,
        timeout_sec=timeout_sec,
        max_bytes=max_bytes,
    )
    return await extractor.extract_video(url)
