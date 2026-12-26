"""
Kurdish Global News Bot — Fast Perceptual Media Deduplication (dHash)

Lightweight 64-bit difference hash (dHash) deduplicator for photos and video frames:
  - Photos: 1 dHash computed from a 9x8 grayscale LANCZOS resize via Pillow.
  - Videos: up to 3 evenly-spaced frames (~20%, 50%, 80% duration) extracted via FFmpeg
    and hashed identically.
  - Match threshold: Hamming distance <= 10 against any published media hash within
    the last 24 hours (tolerant of re-encoding and added corner/text watermarks while
    avoiding unrelated-image collisions).
  - Persistence: in-memory 24h ring buffer + atomic JSON file at
    `kurdish_global_news_bot/data/published_media_hashes.json` (zero Supabase schema changes).
"""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Optional

from PIL import Image, ImageOps, ImageStat

import config

logger = logging.getLogger("processing.media_dedup")

DEFAULT_HASH_STORE_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "published_media_hashes.json"
)
DEFAULT_HAMMING_THRESHOLD: int = 10
DEFAULT_TTL_HOURS: float = 24.0
DEFAULT_MAX_ENTRIES: int = 1000
DEFAULT_VIDEO_FRAME_FRACTIONS: tuple[float, ...] = (0.20, 0.50, 0.80)

_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
)
_VIDEO_SUFFIXES: frozenset[str] = frozenset(
    {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts", ".flv"}
)
_FFMPEG_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", re.IGNORECASE)
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")


def _normalize_hash_hex(value: str) -> str:
    h = (value or "").strip().lower()
    if not _HEX16_RE.fullmatch(h):
        return ""
    return h


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Return Hamming bit distance between two 64-bit hex dHash strings (64 if invalid)."""
    ha = _normalize_hash_hex(hash_a)
    hb = _normalize_hash_hex(hash_b)
    if not ha or not hb:
        return 64
    return (int(ha, 16) ^ int(hb, 16)).bit_count()


def compute_image_dhash(
    source: str | Path | bytes | Image.Image,
    *,
    ignore_flat_frames: bool = True,
) -> str:
    """
    Compute a 64-bit dHash (16-char lowercase hex) from a path, raw bytes, or PIL Image
    using a fast `9x8` grayscale `LANCZOS` resize.

    Returns `""` when unreadable or (when `ignore_flat_frames=True`) when the image is a
    completely flat solid-color / blank black transition frame so unrelated blank frames
    never false-collide at `0000000000000000`.
    """
    owns_image = False
    img: Optional[Image.Image] = None
    try:
        if isinstance(source, Image.Image):
            img = source
        elif isinstance(source, (bytes, bytearray, memoryview)):
            img = Image.open(io.BytesIO(bytes(source)))
            owns_image = True
        else:
            p = Path(source)
            if not p.exists() or p.stat().st_size <= 0:
                return ""
            img = Image.open(p)
            owns_image = True

        gray = ImageOps.grayscale(img.convert("RGB"))
        if ignore_flat_frames:
            extrema = gray.getextrema()
            if extrema[1] - extrema[0] < 6:
                return ""
            stat = ImageStat.Stat(gray)
            if stat.stddev[0] < 1.5:
                return ""

        small = gray.resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata())
        bits = 0
        for row in range(8):
            row_start = row * 9
            for col in range(8):
                bits = (bits << 1) | (1 if pixels[row_start + col] > pixels[row_start + col + 1] else 0)
        return f"{bits:016x}"
    except Exception as exc:
        logger.debug("dHash image calculation failed: %s", str(exc)[:140])
        return ""
    finally:
        if owns_image and img is not None:
            try:
                img.close()
            except Exception:
                pass


def _resolve_ffmpeg_bin() -> Optional[str]:
    try:
        from processing.video_processor import resolve_ffmpeg_binary

        return resolve_ffmpeg_binary()
    except Exception:
        return shutil.which("ffmpeg")


def probe_video_duration(video_path: str | Path, timeout_sec: float = 8.0) -> Optional[float]:
    """Probe video duration in seconds via `ffprobe`, falling back to `ffmpeg -i` stderr."""
    path = Path(video_path)
    if not path.exists() or path.stat().st_size <= 0:
        return None

    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin and "ffprobe" in Path(ffprobe_bin).name.lower():
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                dur = float(proc.stdout.strip())
                if dur > 0:
                    return dur
        except Exception:
            pass

    ffmpeg_bin = _resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        return None
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-i", str(path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        m = _FFMPEG_DURATION_RE.search(proc.stderr or "")
        if m:
            hours, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
            dur = hours * 3600.0 + mins * 60.0 + secs
            if dur > 0:
                return dur
    except Exception:
        pass
    return None


def extract_video_frame_bytes(
    video_path: str | Path,
    timestamp_sec: float,
    *,
    ffmpeg_bin: Optional[str] = None,
    timeout_sec: float = 10.0,
) -> bytes:
    """Extract a single video frame as PNG bytes at `timestamp_sec` using FFmpeg."""
    ff = ffmpeg_bin or _resolve_ffmpeg_bin()
    if not ff:
        return b""
    ts = max(0.0, float(timestamp_sec))
    try:
        proc = subprocess.run(
            [
                ff,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ],
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except Exception as exc:
        logger.debug("FFmpeg frame extraction failed at %.2fs (%s): %s", ts, video_path, str(exc)[:120])
    return b""


def compute_video_dhashes(
    video_path: str | Path,
    *,
    fractions: tuple[float, ...] = DEFAULT_VIDEO_FRAME_FRACTIONS,
    max_frames: int = 3,
) -> list[str]:
    """
    Extract up to 3 evenly-spaced video frames (default ~20%, 50%, 80% duration)
    via FFmpeg and compute their 64-bit dHashes.
    """
    path = Path(video_path)
    if not path.exists() or path.stat().st_size <= 0:
        return []
    ffmpeg_bin = _resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        logger.debug("FFmpeg unavailable; skipping perceptual video dHash for %s", path.name)
        return []

    duration = probe_video_duration(path)
    if duration is not None and duration >= 0.5:
        timestamps = [
            max(0.0, min(duration - 0.05, duration * float(frac)))
            for frac in fractions[:max_frames]
        ]
    elif duration is not None and duration > 0:
        timestamps = [duration * 0.5]
    else:
        timestamps = [0.0]

    hashes: list[str] = []
    for ts in timestamps:
        frame_bytes = extract_video_frame_bytes(path, ts, ffmpeg_bin=ffmpeg_bin)
        if not frame_bytes:
            continue
        h = compute_image_dhash(frame_bytes, ignore_flat_frames=True)
        if h and h not in hashes:
            hashes.append(h)
        if len(hashes) >= max_frames:
            break
    return hashes


def _is_video_path(path: Path) -> bool:
    return path.suffix.lower() in _VIDEO_SUFFIXES


def _is_image_path(path: Path) -> bool:
    return path.suffix.lower() in _IMAGE_SUFFIXES


def compute_media_dhashes(media: str | Path | bytes | Image.Image) -> list[str]:
    """Compute 1 dHash for photos or up to 3 evenly-spaced frame dHashes for videos."""
    if isinstance(media, (bytes, bytearray, memoryview, Image.Image)):
        h = compute_image_dhash(media)
        return [h] if h else []

    path = Path(media)
    if not path.exists() or path.stat().st_size <= 0:
        return []
    if _is_video_path(path):
        return compute_video_dhashes(path)
    if _is_image_path(path):
        h = compute_image_dhash(path)
        return [h] if h else []

    # Unknown extension: try image first, then video fallback
    h = compute_image_dhash(path)
    if h:
        return [h]
    return compute_video_dhashes(path)


class MediaDeduplicator:
    """
    Thread-safe 24-hour perceptual media dHash ring buffer backed by an atomic JSON file
    (`kurdish_global_news_bot/data/published_media_hashes.json`).
    """

    def __init__(
        self,
        store_path: Optional[str | Path] = None,
        *,
        ttl_hours: float = DEFAULT_TTL_HOURS,
        max_distance: int = DEFAULT_HAMMING_THRESHOLD,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> None:
        self._store_path = Path(store_path) if store_path is not None else DEFAULT_HASH_STORE_PATH
        self._ttl_seconds = max(60.0, float(ttl_hours) * 3600.0)
        self._max_distance = max(0, int(max_distance))
        self._max_entries = max(10, int(max_entries))
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []
        self._loaded = False

    @property
    def store_path(self) -> Path:
        return self._store_path

    def _ensure_loaded_locked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self._store_path.exists():
            self._entries = []
            return
        try:
            raw = json.loads(self._store_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                valid: list[dict[str, Any]] = []
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    hashes = [
                        nh for nh in (_normalize_hash_hex(str(x)) for x in (item.get("hashes") or [])) if nh
                    ]
                    ts = float(item.get("ts") or 0.0)
                    if hashes and ts > 0:
                        valid.append(
                            {
                                "hashes": hashes[:3],
                                "ts": ts,
                                "kind": str(item.get("kind") or "media"),
                                "source": str(item.get("source") or ""),
                                "article_id": item.get("article_id"),
                            }
                        )
                self._entries = valid
        except Exception as exc:
            logger.warning("Failed to load media hash cache (%s): %s", self._store_path, str(exc)[:140])
            self._entries = []
        self._prune_locked()

    def _prune_locked(self, now: Optional[float] = None) -> bool:
        ref = time.time() if now is None else float(now)
        cutoff = ref - self._ttl_seconds
        before = len(self._entries)
        self._entries = [e for e in self._entries if float(e.get("ts") or 0.0) >= cutoff]
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries:]
        return len(self._entries) != before

    def _save_locked(self) -> None:
        try:
            self._store_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix="media_hashes_", suffix=".tmp", dir=str(self._store_path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(self._entries, fh, ensure_ascii=False, separators=(",", ":"))
                os.replace(tmp_name, self._store_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except Exception as exc:
            logger.warning("Failed to persist media hash cache (%s): %s", self._store_path, str(exc)[:140])

    def check_hashes(
        self,
        hashes: list[str],
        *,
        max_distance: Optional[int] = None,
        now: Optional[float] = None,
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        """Return `(True, match_info)` if ANY hash in `hashes` matches a 24h stored hash within `max_distance`."""
        clean_new = [nh for nh in (_normalize_hash_hex(h) for h in (hashes or [])) if nh]
        if not clean_new:
            return False, None
        threshold = self._max_distance if max_distance is None else max(0, int(max_distance))

        with self._lock:
            self._ensure_loaded_locked()
            self._prune_locked(now=now)
            best_dist: Optional[int] = None
            best_match: Optional[dict[str, Any]] = None
            for entry in self._entries:
                for stored_h in entry.get("hashes") or ():
                    for new_h in clean_new:
                        dist = hamming_distance(new_h, stored_h)
                        if dist <= threshold and (best_dist is None or dist < best_dist):
                            best_dist = dist
                            best_match = {
                                "distance": dist,
                                "new_hash": new_h,
                                "matched_hash": stored_h,
                                "kind": entry.get("kind", "media"),
                                "source": entry.get("source", ""),
                                "article_id": entry.get("article_id"),
                                "ts": entry.get("ts"),
                            }
            if best_match is not None:
                return True, best_match
        return False, None

    def check_media(
        self,
        media: str | Path | bytes | Image.Image,
        *,
        max_distance: Optional[int] = None,
        now: Optional[float] = None,
    ) -> tuple[bool, Optional[dict[str, Any]], list[str]]:
        """Compute dHash(es) for `media` and return `(is_dup, match_info, computed_hashes)`."""
        hashes = compute_media_dhashes(media)
        if not hashes:
            return False, None, []
        is_dup, match_info = self.check_hashes(hashes, max_distance=max_distance, now=now)
        return is_dup, match_info, hashes

    def is_duplicate(
        self,
        media: str | Path | bytes | Image.Image,
        *,
        max_distance: Optional[int] = None,
    ) -> bool:
        """Return True if `media` perceptually matches any published media within the last 24h."""
        is_dup, _, _ = self.check_media(media, max_distance=max_distance)
        return is_dup

    def record_hashes(
        self,
        hashes: list[str],
        *,
        kind: str = "media",
        source: str = "",
        article_id: Optional[int] = None,
        now: Optional[float] = None,
    ) -> list[str]:
        """Persist up to 3 dHashes in the 24h ring buffer and flush atomically to disk."""
        clean = [nh for nh in (_normalize_hash_hex(h) for h in (hashes or [])) if nh][:3]
        if not clean:
            return []
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._ensure_loaded_locked()
            self._prune_locked(now=ts)
            self._entries.append(
                {
                    "hashes": clean,
                    "ts": ts,
                    "kind": str(kind or "media"),
                    "source": str(source or ""),
                    "article_id": article_id,
                }
            )
            if len(self._entries) > self._max_entries:
                self._entries = self._entries[-self._max_entries:]
            self._save_locked()
        return clean

    def record_media(
        self,
        media: str | Path | bytes | Image.Image,
        *,
        kind: str = "",
        source: str = "",
        article_id: Optional[int] = None,
        now: Optional[float] = None,
    ) -> list[str]:
        """Compute dHash(es) for `media` and record them in the 24h ring buffer."""
        hashes = compute_media_dhashes(media)
        if not hashes:
            return []
        eff_kind = kind
        if not eff_kind:
            if isinstance(media, (str, Path)) and _is_video_path(Path(media)):
                eff_kind = "video"
            else:
                eff_kind = "photo"
        return self.record_hashes(
            hashes, kind=eff_kind, source=source, article_id=article_id, now=now
        )

    def clear(self) -> None:
        with self._lock:
            self._entries = []
            self._loaded = True
            self._save_locked()


_DEFAULT_DEDUP_LOCK = threading.Lock()
_DEFAULT_DEDUP_INSTANCE: Optional[MediaDeduplicator] = None


def get_default_media_deduplicator() -> MediaDeduplicator:
    """Return the process-wide default `MediaDeduplicator` backed by `data/published_media_hashes.json`."""
    global _DEFAULT_DEDUP_INSTANCE
    configured_path = getattr(config, "MEDIA_HASH_STORE_PATH", None)
    target_path = Path(configured_path) if configured_path else DEFAULT_HASH_STORE_PATH
    configured_dist = int(
        getattr(config, "MEDIA_DEDUP_HAMMING_THRESHOLD", DEFAULT_HAMMING_THRESHOLD)
    )
    with _DEFAULT_DEDUP_LOCK:
        if (
            _DEFAULT_DEDUP_INSTANCE is None
            or _DEFAULT_DEDUP_INSTANCE.store_path != target_path
            or _DEFAULT_DEDUP_INSTANCE._max_distance != configured_dist
        ):
            _DEFAULT_DEDUP_INSTANCE = MediaDeduplicator(
                store_path=target_path,
                ttl_hours=float(getattr(config, "MEDIA_DEDUP_TTL_HOURS", DEFAULT_TTL_HOURS)),
                max_distance=configured_dist,
            )
        return _DEFAULT_DEDUP_INSTANCE


def check_duplicate_media(
    media: str | Path | bytes | Image.Image,
    *,
    max_distance: Optional[int] = None,
    deduplicator: Optional[MediaDeduplicator] = None,
) -> tuple[bool, Optional[dict[str, Any]], list[str]]:
    """Check `media` against 24h published perceptual hashes, returning `(is_dup, match_info, hashes)`."""
    if not bool(getattr(config, "ENABLE_PERCEPTUAL_MEDIA_DEDUP", True)):
        return False, None, []
    dedup = deduplicator or get_default_media_deduplicator()
    return dedup.check_media(media, max_distance=max_distance)


def is_duplicate_media(
    media: str | Path | bytes | Image.Image,
    *,
    max_distance: Optional[int] = None,
    deduplicator: Optional[MediaDeduplicator] = None,
) -> bool:
    """Return True if `media` perceptually matches any published photo/video frame from the last 24h."""
    is_dup, _, _ = check_duplicate_media(
        media, max_distance=max_distance, deduplicator=deduplicator
    )
    return is_dup


def record_published_media(
    media: Optional[str | Path | bytes | Image.Image] = None,
    *,
    hashes: Optional[list[str]] = None,
    kind: str = "media",
    source: str = "",
    article_id: Optional[int] = None,
    deduplicator: Optional[MediaDeduplicator] = None,
) -> list[str]:
    """Record dHash(es) for successfully published media in the persistent 24h ring buffer."""
    if not bool(getattr(config, "ENABLE_PERCEPTUAL_MEDIA_DEDUP", True)):
        return []
    dedup = deduplicator or get_default_media_deduplicator()
    if hashes is not None:
        return dedup.record_hashes(hashes, kind=kind, source=source, article_id=article_id)
    if media is not None:
        return dedup.record_media(media, kind=kind, source=source, article_id=article_id)
    return []
