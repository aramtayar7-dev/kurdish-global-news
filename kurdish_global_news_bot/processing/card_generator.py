"""
Kurdish Global News Bot — Branded News Graphic Card Generator

Generates clean 1280x720 broadcast-style news cards using Pillow (PIL):
  - Background image (article image / og:image center-cropped & LANCZOS resized)
    or a sleek dark slate/crimson geometric gradient fallback
  - Smooth dark bottom-55% gradient overlay for crisp legibility
  - Top-right channel logo (assets/logo.png if present, else red/white KGN badge)
  - Colored Kurdish category pill badge above the headline
  - Connected Kurdish Sorani RTL wrapped headline (max 3 lines) rendered via Pillow RAQM
  - Bottom-left subtle @KurdishGlobalNews watermark
"""

from __future__ import annotations

import asyncio
import io
import logging
from pathlib import Path
import re
import tempfile
from typing import Optional

import arabic_reshaper
from arabic_reshaper.letters import LETTERS_ARABIC
from bidi.algorithm import get_display
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps, ImageStat, features

from config import ASSETS_DIR, CARD_HEIGHT, CARD_WIDTH, CHANNEL_HANDLE
from processing.content_formatter import (
    FLAG_EMOJI_TO_FILENAME,
    FILENAME_TO_FLAG_EMOJI,
    _extract_flags_from_text,
    resolve_category_display,
)
from core.importance_ranker import normalize_category
from storage.models import Article

logger = logging.getLogger("processing.card_generator")

_HAS_RAQM: bool = features.check("raqm")

# Extend default Arabic presentation mappings with Sorani Kurdish letters using
# standard TTF-supported Unicode glyphs (avoiding Sarchia PUA U+E000..U+E009).
_KURDISH_LETTER_EXTENSIONS: dict[str, tuple[str, str, str, str]] = {
    "\u06D5": ("\u06D5", "", "", "\uFEEA"),
    "\u06CE": ("\u06CE", "\uFBFE\u065A", "\uFBFF\u065A", "\uFBFD\u065A"),
    "\u06B5": ("\u06B5", "\uFEDF\u065A", "\uFEE0\u065A", "\uFEDE\u065A"),
    "\u0695": ("\u0695", "", "", "\uFEAE"),
}


def _build_kurdish_rtl_reshaper() -> arabic_reshaper.ArabicReshaper:
    """Build an ArabicReshaper configured with Sorani Kurdish contextual forms."""
    reshaper = arabic_reshaper.ArabicReshaper(
        configuration={"support_ligatures": True}
    )
    extended_letters = dict(LETTERS_ARABIC)
    extended_letters.update(_KURDISH_LETTER_EXTENSIONS)
    reshaper.letters = extended_letters
    return reshaper


_RTL_RESHAPER = _build_kurdish_rtl_reshaper()
if not _HAS_RAQM:
    logger.warning(
        "Pillow libraqm is not available in this environment; "
        "using arabic-reshaper + python-bidi RTL fallback (install libfribidi0 libharfbuzz0b libraqm0 for native raqm shaping)."
    )

CATEGORY_COLORS: dict[str, tuple[int, int, int]] = {
    "kurdistan": (217, 119, 6),       # Warm gold / amber
    "military_conflict": (220, 38, 38),  # Crimson red
    "politics_world": (37, 99, 235),     # Broadcast blue
    "economy_markets": (5, 150, 105),    # Emerald green
    "ai_tech": (124, 58, 237),           # Deep violet
    "cybersecurity": (234, 88, 12),      # Alert orange
    "science_space": (8, 145, 178),      # Cosmic teal
}

MARGIN_X = 56
CONTENT_MAX_WIDTH = CARD_WIDTH - (MARGIN_X * 2)  # 1168px

# Adaptive news-card canvas sizes based on downloaded source photo aspect ratio (width / height)
CARD_SIZE_LANDSCAPE: tuple[int, int] = (CARD_WIDTH, CARD_HEIGHT)  # 16:9 (1280x720)
CARD_SIZE_SQUARE: tuple[int, int] = (1080, 1080)                  # 1:1  (1080x1080)
CARD_SIZE_PORTRAIT: tuple[int, int] = (1080, 1350)                # 4:5  (1080x1350)
CARD_ASPECT_LANDSCAPE_MIN: float = 1.15                           # aspect >= 1.15 -> landscape
CARD_ASPECT_SQUARE_MIN: float = 0.85                              # 0.85 <= aspect < 1.15 -> square; < 0.85 -> portrait
CARD_CROP_CENTERING: tuple[float, float] = (0.5, 0.22)            # Upper-biased vertical crop to preserve faces/heads
BOTTOM_LUMINANCE_SAMPLE_RATIO: float = 0.35                       # Inspect bottom ~35% before drawing headline overlay
BRIGHT_BOTTOM_LUMINANCE_THRESHOLD: float = 150.0                  # Bright/white press-release / document threshold (0..255)
BRIGHT_SCRIM_TARGET_ALPHA: int = 240                              # ~94.1% opaque near-black behind bright text zone


def select_card_canvas_size(width: int, height: int) -> tuple[int, int]:
    """
    Choose the target news card canvas dimensions from a source photo's aspect ratio:
      - Landscape (`aspect >= 1.15`): `1280x720` (16:9)
      - Square (`0.85 <= aspect < 1.15`): `1080x1080` (1:1)
      - Portrait / Vertical (`aspect < 0.85`): `1080x1350` (4:5)
    """
    if width <= 0 or height <= 0:
        return CARD_SIZE_LANDSCAPE
    aspect = width / height
    if aspect >= CARD_ASPECT_LANDSCAPE_MIN:
        return CARD_SIZE_LANDSCAPE
    if aspect >= CARD_ASPECT_SQUARE_MIN:
        return CARD_SIZE_SQUARE
    return CARD_SIZE_PORTRAIT

_OUTLET_DATELINE_STRIP_RE = re.compile(
    r"(?:"
    r"هەولێر\s*[-–—:|]+\s*کوردستان\s*(?:24|٢٤)?|"
    r"Erbil\s*[-–—:|]+\s*Kurdistan\s*(?:24)?|"
    r"کوردستان\s*(?:24|٢٤)|"
    r"Kurdistan\s*24|"
    r"\bRudaw\b|"
    r"(?:ڕووداو|رووداو)|"
    r"Sabereen\s+(?:News|Plus)|"
    r"North\s+Press(?:\s+Agency)?"
    r")",
    re.IGNORECASE,
)


def _strip_outlet_datelines(text: str) -> str:
    """Remove news outlet names and datelines before country-flag matching."""
    return _OUTLET_DATELINE_STRIP_RE.sub(" ", text or "")


def detect_country_flag_emoji(text: str) -> Optional[str]:
    """
    Detect the primary country/region flag emoji from `text` using the unified
    ~149-country world flag dictionary (`processing.content_formatter`).
    Selects the FIRST country appearing in `text` (promoting Kurdistan over Iraq
    when both appear in the same headline).
    """
    cleaned = _strip_outlet_datelines(text)
    if not cleaned.strip():
        return None
    flags = _extract_flags_from_text(cleaned, max_flags=12)
    if not flags:
        return None
    winner = flags[0]
    if winner == "🇮🇶" and "☀️" in flags:
        winner = "☀️"
    return winner


def detect_country_flag_filename(text: str) -> Optional[str]:
    """
    Detect the primary country/region flag PNG filename from `text`.
    Strips outlet names/datelines before matching and uses the shared world flag table.
    """
    winner = detect_country_flag_emoji(text)
    if not winner:
        return None
    return FLAG_EMOJI_TO_FILENAME.get(winner)


class NewsCardGenerator:
    """Async Pillow graphic card generator for Kurdish Global News posts."""

    def __init__(
        self,
        assets_dir: Optional[Path] = None,
        channel_handle: str = CHANNEL_HANDLE,
    ) -> None:
        self._assets_dir = assets_dir or ASSETS_DIR
        self._channel_handle = channel_handle or "@KurdishGlobalNews"
        self._font_path = self._resolve_font_path()
        self._logo_path = self._resolve_logo_path()

    def _resolve_font_path(self) -> Optional[Path]:
        """Locate bundled Kurdish-compatible bold TTF font."""
        fonts_dir = self._assets_dir / "fonts"
        candidates = [
            fonts_dir / "Vazirmatn-Bold.ttf",
            fonts_dir / "NotoSansArabic-Bold.ttf",
            fonts_dir / "Vazirmatn.ttf",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _resolve_logo_path(self) -> Optional[Path]:
        """Locate optional PNG channel logo in assets/logo.png or project root logo.png."""
        for candidate in (self._assets_dir / "logo.png", self._assets_dir.parent / "logo.png"):
            if candidate.exists():
                return candidate
        return None

    def _load_font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        """Load TrueType font with Pillow RAQM RTL layout engine when available."""
        if self._font_path is not None:
            try:
                if _HAS_RAQM:
                    return ImageFont.truetype(
                        str(self._font_path),
                        size,
                        layout_engine=ImageFont.Layout.RAQM,
                    )
                return ImageFont.truetype(str(self._font_path), size)
            except Exception as e:
                logger.warning("Failed to load bundled font (%s): %s", self._font_path, e)

        for fallback in ("arialbd.ttf", "tahoma.ttf", "DejaVuSans-Bold.ttf"):
            try:
                return ImageFont.truetype(fallback, size)
            except Exception:
                continue

        return ImageFont.load_default()

    @staticmethod
    def _rtl_kwargs() -> dict[str, str]:
        """Pass direction='rtl' and language='ckb' when libraqm is active for native Sorani shaping."""
        return {"direction": "rtl", "language": "ckb"} if _HAS_RAQM else {}

    @staticmethod
    def _prepare_rtl_text(text: str) -> str:
        """
        Shape and reorder RTL text only when Pillow lacks native `raqm` support.
        On Linux/CI with `libraqm`, return the logical text untouched so HarfBuzz/FriBidi
        renders identifiably as before.
        """
        if not text or _HAS_RAQM:
            return text
        return get_display(_RTL_RESHAPER.reshape(text))

    @staticmethod
    def _draw_rtl_text(
        draw: ImageDraw.ImageDraw,
        xy: tuple[int | float, int | float],
        text: str,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        fill: tuple[int, int, int, int],
        rtl_kw: dict[str, str],
    ) -> None:
        """
        Draw RTL text, anchoring the small-V mark (\u065A) tightly above short Yeh forms
        (\uFBFE, \uFBFF, \uFBFD) when libraqm is unavailable so ێ never shows a floating mark.
        """
        if _HAS_RAQM or "\u065A" not in text:
            draw.text(xy, text, font=font, fill=fill, **rtl_kw)
            return

        short_yehs = ("\uFBFE", "\uFBFF", "\uFBFD")
        clean_chars: list[str] = []
        mark_indices: list[int] = []
        i = 0
        while i < len(text):
            if text[i] == "\u065A" and i + 1 < len(text) and text[i + 1] in short_yehs:
                mark_indices.append(len(clean_chars))
                i += 1
                continue
            clean_chars.append(text[i])
            i += 1

        if not mark_indices:
            draw.text(xy, text, font=font, fill=fill, **rtl_kw)
            return

        clean_text = "".join(clean_chars)
        draw.text(xy, clean_text, font=font, fill=fill, **rtl_kw)
        y_shift = max(1, round(float(getattr(font, "size", 44)) * 0.30))
        x0, y0 = xy
        for idx in mark_indices:
            mx = x0 + draw.textlength(clean_text[:idx], font=font)
            draw.text((mx, y0 + y_shift), "\u065A", font=font, fill=fill)

    def _measure_text(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ) -> tuple[int, int]:
        """Return (width, height) bounding box for text."""
        rtl_kw = self._rtl_kwargs()
        bbox = draw.textbbox((0, 0), text, font=font, **rtl_kw)
        return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])

    def _create_fallback_background(self) -> Image.Image:
        """Generate sleek dark slate & crimson geometric broadcast background (1280x720)."""
        img = Image.new("RGBA", (CARD_WIDTH, CARD_HEIGHT), (12, 18, 32, 255))
        draw = ImageDraw.Draw(img)

        # Vertical slate gradient
        for y in range(CARD_HEIGHT):
            t = y / CARD_HEIGHT
            r = int(12 + (24 - 12) * t)
            g = int(18 + (28 - 18) * t)
            b = int(32 + (46 - 32) * t)
            draw.line([(0, y), (CARD_WIDTH, y)], fill=(r, g, b, 255))

        # Geometric crimson broadcast accents
        overlay = Image.new("RGBA", (CARD_WIDTH, CARD_HEIGHT), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.polygon(
            [(0, 0), (420, 0), (160, CARD_HEIGHT), (0, CARD_HEIGHT)],
            fill=(153, 27, 27, 45),
        )
        odraw.polygon(
            [(880, 0), (CARD_WIDTH, 0), (CARD_WIDTH, 380)],
            fill=(220, 38, 38, 35),
        )
        odraw.line([(0, 0), (CARD_WIDTH, 0)], fill=(220, 38, 38, 220), width=6)

        # Subtle horizontal broadcast grid lines
        for gx in range(0, CARD_WIDTH, 80):
            odraw.line([(gx, 0), (gx, CARD_HEIGHT)], fill=(255, 255, 255, 8), width=1)
        for gy in range(0, CARD_HEIGHT, 80):
            odraw.line([(0, gy), (CARD_WIDTH, gy)], fill=(255, 255, 255, 8), width=1)

        return Image.alpha_composite(img, overlay)

    @staticmethod
    def _layout_metrics(width: int, height: int) -> dict[str, int | float]:
        """Compute proportional layout metrics across 1280x720, 1080x1080, and 1080x1350 canvases."""
        is_default_16x9 = (width == CARD_WIDTH and height == CARD_HEIGHT)
        margin_x = MARGIN_X if width == CARD_WIDTH else max(40, round(width * (MARGIN_X / CARD_WIDTH)))
        content_max_w = max(240, width - (margin_x * 2))
        top_y = 36 if is_default_16x9 else max(32, round(height * 0.035))
        ui_scale = 1.0 if is_default_16x9 else 1.12
        logo_max_h = 76 if is_default_16x9 else max(72, round(min(width, height) * 0.088))
        flag_w = 90 if is_default_16x9 else round(90 * ui_scale)
        flag_h = 56 if is_default_16x9 else round(56 * ui_scale)
        flag_radius = 10 if is_default_16x9 else round(10 * ui_scale)
        footer_margin = 46 if height == CARD_HEIGHT else round(46 * 1.25)
        bottom_padding = 26 if height == CARD_HEIGHT else 34
        return {
            "margin_x": margin_x,
            "content_max_w": content_max_w,
            "top_y": top_y,
            "ui_scale": ui_scale,
            "logo_max_h": logo_max_h,
            "flag_w": flag_w,
            "flag_h": flag_h,
            "flag_radius": flag_radius,
            "footer_margin": footer_margin,
            "bottom_padding": bottom_padding,
        }

    def _prepare_background(
        self,
        image_bytes: Optional[bytes],
        article: Optional[Article] = None,
    ) -> Image.Image:
        """
        Prepare background canvas:
          - Downloaded article photo: adaptive canvas (1280x720 landscape, 1080x1080 square,
            1080x1350 portrait) with face-safe top-biased cropping `(0.5, 0.22)`.
          - No article photo (direct caller only): plain geometric gradient canvas —
            never loads stock/fallback background image files from disk.
        """
        if image_bytes:
            try:
                src = Image.open(io.BytesIO(image_bytes))
                src = ImageOps.exif_transpose(src)
                src = src.convert("RGBA")
                target_size = select_card_canvas_size(src.width, src.height)
                fitted = ImageOps.fit(
                    src,
                    target_size,
                    method=Image.Resampling.LANCZOS,
                    centering=CARD_CROP_CENTERING,
                )
                return fitted
            except Exception as e:
                logger.warning("Background image decode failed (%s); using geometric fallback.", e)

        return self._create_fallback_background()

    @staticmethod
    def _measure_bottom_luminance(
        image: Image.Image,
        bottom_ratio: float = BOTTOM_LUMINANCE_SAMPLE_RATIO,
    ) -> float:
        """Measure average perceptual luminance (0..255) of the bottom ~35% of `image`."""
        w, h = image.size
        if w <= 0 or h <= 0:
            return 0.0
        clamped_ratio = max(0.05, min(1.0, float(bottom_ratio)))
        crop_top = max(0, min(h - 1, int(round(h * (1.0 - clamped_ratio)))))
        bottom_crop = image.crop((0, crop_top, w, h)).convert("L")
        return float(ImageStat.Stat(bottom_crop).mean[0])

    @staticmethod
    def _apply_bottom_gradient(base: Image.Image) -> Image.Image:
        """
        Apply smooth dark bottom gradient and subtle top vignette scaled to canvas size.
        When the bottom ~35% of the source image is bright (luminance > 150, e.g. white
        official press-release statements or document screenshots), draw a much stronger
        opaque dark gradient scrim (~94% opaque near-black across the headline & pill zone)
        so white Sorani text and pills never clash with underlying bright graphics/text.
        """
        w, h = base.size
        gradient = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(gradient)

        bottom_luminance = NewsCardGenerator._measure_bottom_luminance(base)
        is_bright_bottom = bottom_luminance > BRIGHT_BOTTOM_LUMINANCE_THRESHOLD

        if is_bright_bottom:
            # High-contrast opaque scrim for bright/white document images:
            # Smoothly feather in above the pill/headline zone, reaching ~94% opaque near-black
            # (alpha=240..246) across the entire bottom ~35% headline region.
            if h >= 1200:
                ramp_start_ratio = 0.42
                solid_start_ratio = 0.64
            elif h >= 950:
                ramp_start_ratio = 0.38
                solid_start_ratio = 0.63
            else:
                ramp_start_ratio = 0.32
                solid_start_ratio = 0.62

            ramp_start_y = int(h * ramp_start_ratio)
            solid_start_y = max(ramp_start_y + 1, int(h * solid_start_ratio))
            ramp_span = max(1, solid_start_y - ramp_start_y)
            tail_span = max(1, h - solid_start_y)
            target_alpha = BRIGHT_SCRIM_TARGET_ALPHA  # 240 (~94.1% opaque)
            peak_alpha = min(250, target_alpha + 6)   # 246 (~96.5% opaque at bottom edge)

            for y in range(ramp_start_y, solid_start_y):
                t = (y - ramp_start_y) / float(ramp_span)
                smooth_t = t * t * (3.0 - 2.0 * t)
                alpha = int(round(target_alpha * smooth_t))
                draw.line([(0, y), (w, y)], fill=(6, 9, 16, alpha))

            for y in range(solid_start_y, h):
                t = (y - solid_start_y) / float(tail_span)
                alpha = int(round(target_alpha + (peak_alpha - target_alpha) * t))
                draw.line([(0, y), (w, y)], fill=(6, 9, 16, alpha))
        else:
            # Keep upper portrait/square subject region bright while giving bottom text strong contrast
            if h >= 1200:
                start_ratio = 0.52
            elif h >= 950:
                start_ratio = 0.50
            else:
                start_ratio = 0.45
            start_y = int(h * start_ratio)
            span = h - start_y
            for y in range(start_y, h):
                progress = (y - start_y) / max(span, 1)
                alpha = int(242 * (progress ** 1.25))
                draw.line([(0, y), (w, y)], fill=(8, 12, 22, alpha))

        # Top subtle vignette so top-right KGN logo/badge and top-left flag stay readable
        top_vig_h = 120 if h == CARD_HEIGHT else max(110, round(h * 0.14))
        top_vig_peak = 140 if is_bright_bottom else 110
        for y in range(0, top_vig_h):
            alpha = int(top_vig_peak * (1.0 - (y / float(top_vig_h))))
            draw.line([(0, y), (w, y)], fill=(8, 12, 22, alpha))

        # Crisp crimson top border accent
        accent_h = 5 if h == CARD_HEIGHT else max(5, round(h * 0.007))
        draw.rectangle([(0, 0), (w, accent_h)], fill=(220, 38, 38, 255))
        return Image.alpha_composite(base, gradient)

    @staticmethod
    def _prepare_circular_logo(logo_path: Path, max_h: int) -> Image.Image:
        """
        Load `logo_path` as RGBA, crop tightly to the circular black emblem
        (removing any outer white square padding), resize to a crisp square,
        and apply a 4x supersampled anti-aliased circular alpha mask so zero
        white corners or background box appear when composited.
        """
        with Image.open(logo_path) as raw_logo:
            logo = raw_logo.convert("RGBA")

        w0, h0 = logo.size
        corners = (
            logo.getpixel((0, 0)),
            logo.getpixel((w0 - 1, 0)),
            logo.getpixel((0, h0 - 1)),
            logo.getpixel((w0 - 1, h0 - 1)),
        )
        has_white_padding = any(
            a > 16 and r >= 230 and g >= 230 and b >= 230
            for (r, g, b, a) in corners
        )
        if has_white_padding:
            gray = ImageOps.grayscale(logo.convert("RGB"))
            alpha_ch = logo.getchannel("A")
            non_white = gray.point(lambda p: 255 if p < 230 else 0)
            non_trans = alpha_ch.point(lambda p: 255 if p > 16 else 0)
            emblem_mask = ImageChops.darker(non_white, non_trans)
            bbox = emblem_mask.getbbox()
            if bbox is not None:
                x0, y0, x1, y1 = bbox
                bw, bh = x1 - x0, y1 - y0
                inset = max(1, min(bw, bh) // 400) if min(bw, bh) >= 64 else 0
                if bw > inset * 2 and bh > inset * 2:
                    logo = logo.crop((x0 + inset, y0 + inset, x1 - inset, y1 - inset))
                else:
                    logo = logo.crop(bbox)
        else:
            bbox = logo.getchannel("A").getbbox()
            if bbox is not None:
                logo = logo.crop(bbox)

        target_size = max(1, min(int(max_h), max(logo.width, logo.height)))
        if logo.size != (target_size, target_size):
            logo = logo.resize((target_size, target_size), Image.Resampling.LANCZOS)

        ss = 4
        mask_hi = Image.new("L", (target_size * ss, target_size * ss), 0)
        mask_draw = ImageDraw.Draw(mask_hi)
        mask_draw.ellipse((0, 0, target_size * ss - 1, target_size * ss - 1), fill=255)
        circle_mask = mask_hi.resize((target_size, target_size), Image.Resampling.LANCZOS)

        combined_alpha = ImageChops.multiply(logo.getchannel("A"), circle_mask)
        logo.putalpha(combined_alpha)
        return logo

    def _draw_logo_or_badge(self, canvas: Image.Image) -> None:
        """Render assets/logo.png or a red/white KGN broadcast badge scaled in the top-right corner."""
        w, h = canvas.size
        metrics = self._layout_metrics(w, h)
        margin_x = int(metrics["margin_x"])
        top_y = int(metrics["top_y"])
        max_h = int(metrics["logo_max_h"])
        ui_scale = float(metrics["ui_scale"])

        if self._logo_path is not None:
            try:
                logo = self._prepare_circular_logo(self._logo_path, max_h=max_h)
                pos_x = w - margin_x - logo.width
                canvas.alpha_composite(logo, dest=(pos_x, top_y))
                return
            except Exception as e:
                logger.warning("Failed to draw logo.png (%s); drawing KGN badge.", e)

        # Draw crisp red/white KGN broadcast badge
        draw = ImageDraw.Draw(canvas)
        badge_font = self._load_font(round(28 * ui_scale))
        sub_font = self._load_font(round(18 * ui_scale))
        kgn_text = "KGN"
        kgn_w, kgn_h = self._measure_text(draw, kgn_text, badge_font)
        news_text = "NEWS"
        news_w, news_h = self._measure_text(draw, news_text, sub_font)

        pad_x = round(18 * ui_scale)
        kgn_box_w = kgn_w + (pad_x * 2)
        news_box_w = news_w + (pad_x * 2)
        box_h = round(46 * ui_scale)
        right_edge = w - margin_x
        radius = round(8 * ui_scale)

        # White NEWS box on left side of badge
        news_x0 = right_edge - kgn_box_w - news_box_w
        draw.rounded_rectangle(
            [(news_x0, top_y), (news_x0 + news_box_w + 8, top_y + box_h)],
            radius=radius,
            fill=(248, 250, 252, 245),
        )
        draw.text(
            (news_x0 + pad_x, top_y + (box_h - news_h) // 2 - 2),
            news_text,
            font=sub_font,
            fill=(15, 23, 42, 255),
        )

        # Crimson KGN box at far top-right
        kgn_x0 = right_edge - kgn_box_w
        draw.rounded_rectangle(
            [(kgn_x0, top_y), (right_edge, top_y + box_h)],
            radius=radius,
            fill=(220, 38, 38, 255),
        )
        draw.text(
            (kgn_x0 + pad_x, top_y + (box_h - kgn_h) // 2 - 4),
            kgn_text,
            font=badge_font,
            fill=(255, 255, 255, 255),
        )

    def _wrap_headline(
        self,
        draw: ImageDraw.ImageDraw,
        headline: str,
        max_width: int,
    ) -> tuple[list[str], ImageFont.FreeTypeFont | ImageFont.ImageFont, int]:
        """
        Wrap Sorani headline cleanly at word boundaries, stepping down font size
        proportionally to canvas dimensions to prevent mid-word/mid-number truncation.
        """
        words = headline.split()
        if not words:
            font = self._load_font(46)
            return [""], font, 62

        draw_im = getattr(draw, "im", None)
        canvas_height = int(draw_im.size[1]) if draw_im is not None and hasattr(draw_im, "size") else CARD_HEIGHT

        if canvas_height >= 1000:
            ladder: tuple[tuple[int, int, float], ...] = (
                (52, 3, 1.40),
                (46, 3, 1.40),
                (42, 4, 1.38),
                (36, 4, 1.36),
                (32, 5, 1.34),
            )
            fallback_size = 32
            fallback_max_lines = 5
        else:
            ladder = (
                (50, 3, 1.42),
                (44, 3, 1.42),
                (38, 3, 1.40),
                (34, 4, 1.36),
                (30, 4, 1.34),
            )
            fallback_size = 30
            fallback_max_lines = 4

        lines: list[str] = []
        for font_size, max_lines, line_mult in ladder:
            font = self._load_font(font_size)
            lines = []
            current = ""

            for word in words:
                candidate = f"{current} {word}".strip() if current else word
                w, _ = self._measure_text(draw, candidate, font)
                if w <= max_width:
                    current = candidate
                else:
                    if current:
                        lines.append(current)
                    current = word

            if current:
                lines.append(current)

            if len(lines) <= max_lines:
                return lines, font, int(font_size * line_mult)

        # Still exceeds max lines at minimum font size: cap cleanly at word boundary without dangling connectors
        font = self._load_font(fallback_size)
        capped = list(lines[:fallback_max_lines])
        if capped:
            last_line = capped[-1].rstrip(" :؛،,-–—|")
            last_parts = last_line.rsplit(" ", 1)
            if len(last_parts) == 2 and last_parts[1] in {"و", "بۆ", "لە", "بە", "کە", "نزیکەی"}:
                last_line = last_parts[0].rstrip(" :؛،,-–—|")
            capped[-1] = last_line
        return capped, font, int(fallback_size * 1.34)

    def _resolve_article_flag_emoji(self, article: Article) -> Optional[str]:
        """
        Resolve the primary country flag emoji for the branded photo card:
          1. ALWAYS select the FIRST country detected in the headline (`translated_title`,
             then `original_title`) — never overridden by countries in the body.
          2. Fall back to the body (`translated_summary`, then `original_summary`) ONLY when
             neither headline mentions any country (stripping outlet datelines and blocking
             Kurdistan false positives on foreign articles).
        """
        # 1. Strict headline-first priority (after stripping any hallucinated country absent from source & summary)
        verified_tr_title = article.translated_title or ""
        orig_blob = f"{article.original_title or ''} {article.original_summary or ''}".strip()
        if verified_tr_title and orig_blob:
            from processing.sorani_linter import strip_hallucinated_headline_countries

            verified_tr_title, _ = strip_hallucinated_headline_countries(
                verified_tr_title,
                source_text=orig_blob,
                translated_summary=article.translated_summary or "",
            )
        for headline_cand in (
            verified_tr_title,
            article.original_title or "",
        ):
            emoji = detect_country_flag_emoji(headline_cand)
            if emoji is not None:
                return emoji

        # 2. Body fallback ONLY when headline has no country
        allow_kurdistan_flag = True
        try:
            from core.importance_ranker import _is_foreign_headline_without_kurdistan

            if _is_foreign_headline_without_kurdistan(article):
                allow_kurdistan_flag = False
        except Exception:
            pass

        for body_cand in (
            article.translated_summary or "",
            article.original_summary or "",
        ):
            cleaned = _strip_outlet_datelines(body_cand)
            if not cleaned.strip():
                continue
            flags = _extract_flags_from_text(cleaned, max_flags=6)
            if not allow_kurdistan_flag:
                flags = [f for f in flags if f != "☀️"]
            if flags:
                winner = flags[0]
                if winner == "🇮🇶" and "☀️" in flags and allow_kurdistan_flag:
                    winner = "☀️"
                return winner
        return None

    def _resolve_article_flag_path(self, article: Article) -> Optional[Path]:
        """Resolve local PNG flag icon using strict headline-first (body fallback only if headline has no country)."""
        emoji = self._resolve_article_flag_emoji(article)
        if not emoji:
            return None
        filename = FLAG_EMOJI_TO_FILENAME.get(emoji)
        if not filename:
            return None
        flag_path = self._assets_dir / "flags" / filename
        return flag_path if flag_path.exists() else None

    def _draw_country_flag_badge(self, canvas: Image.Image, flag_path: Path) -> None:
        """Draw a polished rounded country flag badge proportionally scaled in the top-left corner."""
        try:
            with Image.open(flag_path) as raw_flag:
                flag_rgba = raw_flag.convert("RGBA")
        except Exception as e:
            logger.warning("Failed to load country flag icon (%s): %s", flag_path, e)
            return

        w, h = canvas.size
        metrics = self._layout_metrics(w, h)
        flag_w = int(metrics["flag_w"])
        flag_h = int(metrics["flag_h"])
        radius = int(metrics["flag_radius"])
        pos_x = int(metrics["margin_x"])
        pos_y = int(metrics["top_y"])

        flag_resized = flag_rgba.resize((flag_w, flag_h), Image.Resampling.LANCZOS)

        # Anti-aliased supersampled rounded mask
        scale = 4
        mask_hi = Image.new("L", (flag_w * scale, flag_h * scale), 0)
        ImageDraw.Draw(mask_hi).rounded_rectangle(
            [(0, 0), (flag_w * scale - 1, flag_h * scale - 1)],
            radius=radius * scale,
            fill=255,
        )
        mask = mask_hi.resize((flag_w, flag_h), Image.Resampling.LANCZOS)

        rounded_flag = Image.new("RGBA", (flag_w, flag_h), (0, 0, 0, 0))
        rounded_flag.paste(flag_resized, (0, 0), mask)

        # Subtle drop shadow and crisp thin frame border so dark/light bands stay legible
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.rounded_rectangle(
            [(pos_x + 2, pos_y + 3), (pos_x + flag_w + 2, pos_y + flag_h + 3)],
            radius=radius,
            fill=(0, 0, 0, 145),
        )
        canvas.alpha_composite(overlay)
        canvas.alpha_composite(rounded_flag, dest=(pos_x, pos_y))

        border_draw = ImageDraw.Draw(canvas)
        border_draw.rounded_rectangle(
            [(pos_x, pos_y), (pos_x + flag_w - 1, pos_y + flag_h - 1)],
            radius=radius,
            outline=(255, 255, 255, 195),
            width=1,
        )

    @staticmethod
    def _resolve_card_headline_text(article: Article, *, effective_breaking: bool = False) -> str:
        """
        Resolve clean card overlay headline:
          - Strips leading breaking prefixes (`بەپەلە |`, `عاجل |`, `🔴`, etc.) so the text
            never visually duplicates the red `بەپەلە` pill badge on breaking cards.
          - Heals mid-word / mid-number truncated headlines (e.g. `... نزیکەی ٣.`) from the
            complete first sentence of `translated_summary` when available.
        """
        from processing.content_formatter import (
            _normalize_for_duplicate_check,
            _split_sentences_number_safe,
            strip_leading_breaking_prefix,
        )
        from processing.sorani_linter import normalize_numerals_to_ascii

        raw_head = (article.translated_title or article.original_title or "").strip()
        cleaned_head = strip_leading_breaking_prefix(raw_head) if (effective_breaking or raw_head) else raw_head

        raw_sum = (article.translated_summary or "").strip()
        if raw_sum and cleaned_head:
            first_sents = _split_sentences_number_safe(strip_leading_breaking_prefix(raw_sum))
            if first_sents:
                first_sent = strip_leading_breaking_prefix(first_sents[0])
                norm_h = _normalize_for_duplicate_check(cleaned_head)
                norm_f = _normalize_for_duplicate_check(first_sent)
                if (
                    len(norm_h) >= 18
                    and norm_f.startswith(norm_h)
                    and len(first_sent) > len(cleaned_head)
                    and len(first_sent) <= 260
                ):
                    return normalize_numerals_to_ascii(first_sent)

        return normalize_numerals_to_ascii(cleaned_head)

    def render_card_sync(
        self,
        article: Article,
        image_bytes: Optional[bytes] = None,
        is_breaking: Optional[bool] = None,
    ) -> bytes:
        """Synchronously render adaptive branded JPEG news card (16:9, 1:1, or 4:5) and return bytes."""
        bg = self._prepare_background(image_bytes, article=article)
        canvas_w, canvas_h = bg.size
        metrics = self._layout_metrics(canvas_w, canvas_h)
        margin_x = int(metrics["margin_x"])
        content_max_w = int(metrics["content_max_w"])
        top_y = int(metrics["top_y"])
        logo_max_h = int(metrics["logo_max_h"])
        ui_scale = float(metrics["ui_scale"])
        footer_margin = int(metrics["footer_margin"])
        bottom_padding = int(metrics["bottom_padding"])

        canvas = self._apply_bottom_gradient(bg)
        self._draw_logo_or_badge(canvas)
        flag_path = self._resolve_article_flag_path(article)
        if flag_path is not None:
            self._draw_country_flag_badge(canvas, flag_path)

        draw = ImageDraw.Draw(canvas)
        rtl_kw = self._rtl_kwargs()
        effective_breaking = (
            bool(getattr(article, "is_breaking", False))
            if is_breaking is None
            else bool(is_breaking)
        )

        # Resolve category label & pill badge color (strictly guarding against non-Kurdistan false positives)
        from core.importance_ranker import is_genuine_kurdistan_event, is_politics_or_war

        canonical_cat = normalize_category(
            article.category,
            text_hint=f"{article.original_title or ''} {article.translated_title or ''}".strip(),
        )
        if canonical_cat == "kurdistan" and not is_genuine_kurdistan_event(article):
            canonical_cat = "military_conflict" if is_politics_or_war(article) else "politics_world"
        kurdish_cat, _ = resolve_category_display(canonical_cat)
        pill_color = CATEGORY_COLORS.get(canonical_cat, (37, 99, 235))

        headline_text = self._resolve_card_headline_text(
            article, effective_breaking=effective_breaking
        )
        lines, headline_font, line_height = self._wrap_headline(
            draw,
            headline_text,
            max_width=content_max_w,
        )

        # Compute bottom-up layout coordinates scaled to canvas dimensions
        footer_y = canvas_h - footer_margin
        total_headline_h = len(lines) * line_height
        headline_top_y = footer_y - bottom_padding - total_headline_h

        # 1. Category pill badge (+ optional breaking "بەپەلە" badge) above headline
        pill_font = self._load_font(round(25 * ui_scale))
        rendered_cat = self._prepare_rtl_text(kurdish_cat)
        cat_w, cat_h = self._measure_text(draw, rendered_cat, pill_font)
        pill_pad_x = round(20 * ui_scale)
        pill_h = round(44 * ui_scale)
        pill_w = cat_w + (pill_pad_x * 2)
        pill_radius = round(12 * ui_scale)
        pill_gap = round(18 * ui_scale)
        right_edge = canvas_w - margin_x
        min_pill_y = max(120, top_y + logo_max_h + 24)
        pill_y = max(min_pill_y, headline_top_y - pill_h - pill_gap)
        pill_x0 = max(margin_x, right_edge - pill_w)

        draw.rounded_rectangle(
            [(pill_x0, pill_y), (right_edge, pill_y + pill_h)],
            radius=pill_radius,
            fill=(*pill_color, 245),
        )
        self._draw_rtl_text(
            draw,
            (right_edge - pill_pad_x - cat_w, pill_y + (pill_h - cat_h) // 2 - 4),
            rendered_cat,
            font=pill_font,
            fill=(255, 255, 255, 255),
            rtl_kw=rtl_kw,
        )

        if effective_breaking:
            rendered_breaking = self._prepare_rtl_text("بەپەلە")
            brk_w, brk_h = self._measure_text(draw, rendered_breaking, pill_font)
            brk_pad_x = round(18 * ui_scale)
            brk_pill_w = brk_w + (brk_pad_x * 2)
            brk_x1 = pill_x0 - round(12 * ui_scale)
            brk_x0 = brk_x1 - brk_pill_w
            if brk_x0 >= margin_x:
                draw.rounded_rectangle(
                    [(brk_x0, pill_y), (brk_x1, pill_y + pill_h)],
                    radius=pill_radius,
                    fill=(220, 38, 38, 255),
                )
                self._draw_rtl_text(
                    draw,
                    (brk_x1 - brk_pad_x - brk_w, pill_y + (pill_h - brk_h) // 2 - 4),
                    rendered_breaking,
                    font=pill_font,
                    fill=(255, 255, 255, 255),
                    rtl_kw=rtl_kw,
                )

        # 2. Bold wrapped Sorani headline (right-aligned)
        cur_y = headline_top_y
        for line in lines:
            if not line:
                cur_y += line_height
                continue
            rendered_line = self._prepare_rtl_text(line)
            line_w, _ = self._measure_text(draw, rendered_line, headline_font)
            line_x = max(margin_x, right_edge - line_w)
            # Subtle drop shadow
            self._draw_rtl_text(
                draw,
                (line_x + 2, cur_y + 2),
                rendered_line,
                font=headline_font,
                fill=(0, 0, 0, 185),
                rtl_kw=rtl_kw,
            )
            self._draw_rtl_text(
                draw,
                (line_x, cur_y),
                rendered_line,
                font=headline_font,
                fill=(255, 255, 255, 255),
                rtl_kw=rtl_kw,
            )
            cur_y += line_height

        # 3. Bottom accent bar & @KurdishGlobalNews subtle branding (bottom-left only; no external source badge)
        draw.line(
            [(margin_x, footer_y - 12), (right_edge, footer_y - 12)],
            fill=(255, 255, 255, 45),
            width=1,
        )
        wm_font = self._load_font(round(22 * ui_scale))
        draw.text(
            (margin_x, footer_y),
            self._channel_handle,
            font=wm_font,
            fill=(226, 232, 240, 215),
        )

        rgb = canvas.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92, optimize=True)
        return buf.getvalue()

    async def generate_card_bytes(
        self,
        article: Article,
        image_bytes: Optional[bytes] = None,
        is_breaking: Optional[bool] = None,
    ) -> bytes:
        """Asynchronously generate a 1280x720 news graphic card as JPEG bytes."""
        return await asyncio.to_thread(
            self.render_card_sync, article, image_bytes, is_breaking
        )

    @staticmethod
    async def _write_temp_jpeg(card_bytes: bytes, prefix: str) -> Path:
        """Persist card JPEG bytes cleanly into a temporary file."""
        def _write_temp() -> Path:
            with tempfile.NamedTemporaryFile(
                prefix=prefix, suffix=".jpg", delete=False
            ) as tmp:
                tmp.write(card_bytes)
                return Path(tmp.name)

        return await asyncio.to_thread(_write_temp)

    async def generate_card_file(
        self,
        article: Article,
        image_bytes: Optional[bytes] = None,
        is_breaking: Optional[bool] = None,
    ) -> Path:
        """Asynchronously generate a temporary JPEG card file and return its Path."""
        card_bytes = await self.generate_card_bytes(
            article, image_bytes=image_bytes, is_breaking=is_breaking
        )
        return await self._write_temp_jpeg(card_bytes, prefix="kgn_card_")

    def render_digest_card_sync(self, date_label: str, story_count: int) -> bytes:
        """
        Synchronously render the 1280x720 nightly digest broadcast cover card
        (dark navy/crimson/gold theme, transparent circular logo, bold Sorani RTL title & subtitle).
        """
        canvas = Image.new("RGBA", (CARD_WIDTH, CARD_HEIGHT), (8, 13, 28, 255))
        draw = ImageDraw.Draw(canvas)
        rtl_kw = self._rtl_kwargs()

        # Deep navy vertical gradient
        for y in range(CARD_HEIGHT):
            t = y / CARD_HEIGHT
            r = int(7 + (17 - 7) * t)
            g = int(12 + (24 - 12) * t)
            b = int(28 + (52 - 28) * t)
            draw.line([(0, y), (CARD_WIDTH, y)], fill=(r, g, b, 255))

        # Geometric crimson & gold broadcast layer
        overlay = Image.new("RGBA", (CARD_WIDTH, CARD_HEIGHT), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.polygon(
            [(0, 0), (540, 0), (220, CARD_HEIGHT), (0, CARD_HEIGHT)],
            fill=(153, 27, 27, 70),
        )
        odraw.polygon(
            [(940, 0), (CARD_WIDTH, 0), (CARD_WIDTH, 420)],
            fill=(217, 119, 6, 42),
        )
        # Subtle grid lines
        for gx in range(0, CARD_WIDTH, 80):
            odraw.line([(gx, 0), (gx, CARD_HEIGHT)], fill=(255, 255, 255, 8), width=1)
        for gy in range(0, CARD_HEIGHT, 80):
            odraw.line([(0, gy), (CARD_WIDTH, gy)], fill=(255, 255, 255, 8), width=1)

        # Top crimson + gold accent frame lines
        odraw.rectangle([(0, 0), (CARD_WIDTH, 6)], fill=(220, 38, 38, 255))
        odraw.rectangle([(0, 6), (CARD_WIDTH, 9)], fill=(234, 179, 8, 220))
        odraw.rectangle([(0, CARD_HEIGHT - 5), (CARD_WIDTH, CARD_HEIGHT)], fill=(217, 119, 6, 235))

        canvas = Image.alpha_composite(canvas, overlay)

        # Clean alpha-composited circular channel logo at top-right (zero white box)
        self._draw_logo_or_badge(canvas)

        draw = ImageDraw.Draw(canvas)
        right_edge = CARD_WIDTH - MARGIN_X

        # Nightly edition pill badge (gold background)
        badge_text = self._prepare_rtl_text("وەشانی شەوانە")
        badge_font = self._load_font(26)
        bw, bh = self._measure_text(draw, badge_text, badge_font)
        pill_pad_x = 24
        pill_h = 46
        pill_w = bw + (pill_pad_x * 2)
        pill_y = 260
        draw.rounded_rectangle(
            [(right_edge - pill_w, pill_y), (right_edge, pill_y + pill_h)],
            radius=12,
            fill=(217, 119, 6, 250),
        )
        draw.text(
            (right_edge - pill_pad_x - bw, pill_y + (pill_h - bh) // 2 - 4),
            badge_text,
            font=badge_font,
            fill=(255, 255, 255, 255),
            **rtl_kw,
        )

        # Main RTL title: پوختەی هەواڵەکانی ئەمڕۆ
        main_title = self._prepare_rtl_text("پوختەی هەواڵەکانی ئەمڕۆ")
        title_font = self._load_font(62)
        tw, th = self._measure_text(draw, main_title, title_font)
        if tw > CONTENT_MAX_WIDTH:
            title_font = self._load_font(52)
            tw, th = self._measure_text(draw, main_title, title_font)
        title_y = pill_y + pill_h + 28
        title_x = max(MARGIN_X, right_edge - tw)
        draw.text((title_x + 3, title_y + 3), main_title, font=title_font, fill=(0, 0, 0, 190), **rtl_kw)
        draw.text((title_x, title_y), main_title, font=title_font, fill=(255, 255, 255, 255), **rtl_kw)

        # Subtitle: Kurdish date + story count
        subtitle = self._prepare_rtl_text(f"{date_label}  •  گرنگترین {story_count} هەواڵی ڕۆژ")
        sub_font = self._load_font(32)
        sw, _ = self._measure_text(draw, subtitle, sub_font)
        if sw > CONTENT_MAX_WIDTH:
            sub_font = self._load_font(26)
            sw, _ = self._measure_text(draw, subtitle, sub_font)
        sub_y = title_y + th + 32
        sub_x = max(MARGIN_X, right_edge - sw)
        draw.text((sub_x, sub_y), subtitle, font=sub_font, fill=(253, 224, 71, 245), **rtl_kw)

        # Divider + bottom-left branding @KurdishGlobalNews
        footer_y = CARD_HEIGHT - 54
        draw.line([(MARGIN_X, footer_y - 14), (right_edge, footer_y - 14)], fill=(255, 255, 255, 45), width=1)
        wm_font = self._load_font(24)
        draw.text((MARGIN_X, footer_y), self._channel_handle, font=wm_font, fill=(226, 232, 240, 225))

        rgb = canvas.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92, optimize=True)
        return buf.getvalue()

    async def generate_digest_card_bytes(self, date_label: str, story_count: int) -> bytes:
        """Asynchronously render the 1280x720 nightly digest cover card as JPEG bytes."""
        return await asyncio.to_thread(self.render_digest_card_sync, date_label, story_count)

    async def generate_digest_card(self, date_label: str, story_count: int) -> Path:
        """Asynchronously generate a temporary JPEG nightly digest cover card file and return its Path."""
        card_bytes = await self.generate_digest_card_bytes(date_label, story_count)
        return await self._write_temp_jpeg(card_bytes, prefix="kgn_digest_")
