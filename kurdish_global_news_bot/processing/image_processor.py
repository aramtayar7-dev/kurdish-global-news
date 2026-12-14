"""
Kurdish Global News Bot — Image Branding & Album Photo Watermarker

Overlays the circular KGN corner logo (`assets/logo.png`) onto album photos
before `send_media_group` upload, matching the video watermark's subtle scale,
1:1 circular geometry, and top-right placement.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import tempfile
from typing import Optional

from PIL import Image, ImageDraw, ImageOps

from processing.video_processor import (
    WATERMARK_LOGO_MIN_PX,
    cleanup_video_file,
    compute_square_logo_size,
    resolve_logo_path,
)

logger = logging.getLogger("processing.image_processor")

DEFAULT_PHOTO_LOGO_OPACITY: float = 0.78
DEFAULT_PHOTO_LOGO_MARGIN_RATIO: float = 0.025


def _prepare_circular_logo_rgba(
    logo_path: Path,
    size: int,
    opacity: float = DEFAULT_PHOTO_LOGO_OPACITY,
) -> Image.Image:
    """
    Load `logo_path` as RGBA, fit cleanly into a strict 1:1 square (`size x size`)
    preserving its exact aspect ratio, apply a crisp anti-aliased circular mask,
    and scale alpha by `opacity`.
    """
    sq = max(WATERMARK_LOGO_MIN_PX, int(size))
    eff_opacity = max(0.25, min(1.0, float(opacity)))

    with Image.open(logo_path) as raw_logo:
        rgba = raw_logo.convert("RGBA")
        # Fit into square canvas preserving aspect ratio (zero oval distortion)
        side = max(rgba.width, rgba.height, 1)
        square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        paste_x = (side - rgba.width) // 2
        paste_y = (side - rgba.height) // 2
        square.paste(rgba, (paste_x, paste_y), rgba)
        resized = square.resize((sq, sq), Image.Resampling.LANCZOS)

    # Anti-aliased 4x supersampled circular alpha mask
    mask_hi = Image.new("L", (sq * 4, sq * 4), 0)
    draw = ImageDraw.Draw(mask_hi)
    draw.ellipse((0, 0, sq * 4 - 1, sq * 4 - 1), fill=255)
    circle_mask = mask_hi.resize((sq, sq), Image.Resampling.LANCZOS)

    r, g, b, alpha = resized.split()
    # Combine original alpha, circular mask, and subtle opacity factor
    combined_alpha = Image.new("L", (sq, sq), 0)
    a_px = alpha.load()
    m_px = circle_mask.load()
    c_px = combined_alpha.load()
    if a_px is not None and m_px is not None and c_px is not None:
        for y in range(sq):
            for x in range(sq):
                c_px[x, y] = int((a_px[x, y] * m_px[x, y] / 255.0) * eff_opacity)
    return Image.merge("RGBA", (r, g, b, combined_alpha))


def _compute_corner_position(
    width: int,
    height: int,
    logo_size: int,
    corner: str = "top_right",
) -> tuple[int, int]:
    """Compute `(x, y)` watermark placement with clean subtle padding (12px on low-res, capped at 28px)."""
    short_side = min(max(1, int(width)), max(1, int(height)))
    margin = max(12, min(28, int(short_side * DEFAULT_PHOTO_LOGO_MARGIN_RATIO)))
    norm = (corner or "top_right").strip().lower()
    if norm == "top_left":
        return margin, margin
    if norm == "bottom_left":
        return margin, max(0, height - logo_size - margin)
    if norm == "bottom_right":
        return max(0, width - logo_size - margin), max(0, height - logo_size - margin)
    # Default: top_right
    return max(0, width - logo_size - margin), margin


def stamp_kgn_logo_on_photo(
    input_path: str | Path,
    *,
    logo_path: Optional[Path] = None,
    opacity: float = DEFAULT_PHOTO_LOGO_OPACITY,
    corner: str = "top_right",
) -> tuple[Path, bool]:
    """
    Overlay the circular KGN corner logo onto `input_path` and write to a new temp `.jpg`.

    Returns `(stamped_temp_path, True)` on success. The caller MUST delete the returned
    temp file in a `finally:` block.
    If logo overlay fails for any reason, logs a `WARNING` and returns `(Path(input_path), False)`
    so the original photo is still published without being dropped.
    """
    src_path = Path(input_path)
    if not src_path.exists() or src_path.stat().st_size <= 0:
        logger.warning("Album photo logo overlay skipped (file missing/empty): %s", src_path)
        return src_path, False

    resolved_logo = logo_path if logo_path is not None else resolve_logo_path()
    if resolved_logo is None or not Path(resolved_logo).exists():
        logger.warning(
            "KGN logo asset missing (%s); falling back to original album photo.",
            resolved_logo,
        )
        return src_path, False

    out_path: Optional[Path] = None
    try:
        with Image.open(src_path) as raw_img:
            base = ImageOps.exif_transpose(raw_img).convert("RGBA")
            w, h = base.size
            if w <= 0 or h <= 0:
                logger.warning("Album photo has invalid dimensions (%dx%d); using original.", w, h)
                return src_path, False

            sq = min(compute_square_logo_size(w, h), max(WATERMARK_LOGO_MIN_PX, min(w, h) // 3))
            logo_rgba = _prepare_circular_logo_rgba(Path(resolved_logo), sq, opacity=opacity)
            pos = _compute_corner_position(w, h, sq, corner=corner)
            base.alpha_composite(logo_rgba, dest=pos)
            rgb_out = base.convert("RGB")

        with tempfile.NamedTemporaryFile(
            prefix="kgn_album_wm_", suffix=".jpg", delete=False
        ) as tmp:
            out_path = Path(tmp.name)

        rgb_out.save(out_path, format="JPEG", quality=92, optimize=True)
        if not out_path.exists() or out_path.stat().st_size <= 0:
            cleanup_video_file(out_path)
            logger.warning("Album photo logo overlay wrote empty output; falling back to original.")
            return src_path, False

        return out_path, True
    except Exception as exc:
        cleanup_video_file(out_path)
        logger.warning(
            "Album photo logo overlay failed (%s); falling back to original photo: %s",
            src_path.name,
            str(exc)[:160],
        )
        return src_path, False


async def stamp_kgn_logo_on_photo_async(
    input_path: str | Path,
    *,
    logo_path: Optional[Path] = None,
    opacity: float = DEFAULT_PHOTO_LOGO_OPACITY,
    corner: str = "top_right",
) -> tuple[Path, bool]:
    """Non-blocking async wrapper around `stamp_kgn_logo_on_photo`."""
    return await asyncio.to_thread(
        stamp_kgn_logo_on_photo,
        input_path,
        logo_path=logo_path,
        opacity=opacity,
        corner=corner,
    )


def _validate_and_read_image_bytes(image_path: Path) -> bytes:
    """Read image bytes and verify Pillow can decode the image cleanly."""
    raw = image_path.read_bytes()
    if not raw:
        raise ValueError("empty_image_file")
    with Image.open(image_path) as img:
        img.verify()
    return raw


async def download_telethon_image_bytes(
    telethon_url: str,
    *,
    timeout_sec: float = 45.0,
) -> Optional[bytes]:
    """
    Lazily download a single `telethon://<channel>/<msg_id>` photo into a temp file,
    validate and return its raw image bytes for branded news card generation, and
    ALWAYS delete the temporary file in a `finally:` block.

    Logs a clear `WARNING` with the exact failure reason and returns `None` if download
    or image decoding fails so the caller can safely fall back to a Smart Background.
    """
    from sources.telethon_client import download_telethon_photo_to_temp, is_telethon_video_url

    if not is_telethon_video_url(telethon_url):
        return None

    tmp_path: Optional[Path] = None
    try:
        tmp_path, err = await download_telethon_photo_to_temp(
            telethon_url.strip(),
            timeout_sec=float(timeout_sec),
        )
        if tmp_path is None:
            logger.warning(
                "Telethon single-photo download failed (%s): %s — falling back to stock background.",
                telethon_url[:90],
                err or "unknown_error",
            )
            return None
        return await asyncio.to_thread(_validate_and_read_image_bytes, tmp_path)
    except Exception as exc:
        logger.warning(
            "Telethon single-photo decode/read failed (%s): %s — falling back to stock background.",
            telethon_url[:90],
            str(exc)[:160],
        )
        return None
    finally:
        cleanup_video_file(tmp_path)
