"""
Kurdish Global News Bot — Breaking News Tiering & Live Post Updating

Built on top of Event Fingerprinting and SQLite `published_events` tracking:
  1. Breaking News Detection (`🔴 بەپەلە`):
     - Multi-source corroboration: >= `BREAKING_MIN_SOURCES` (default: 2) independent
       trusted sources reporting the same `event_fingerprint` within
       `BREAKING_WINDOW_MINUTES` (default: 15), OR
     - Tier-1 high-urgency trigger (`importance_score >= BREAKING_TIER1_MIN_SCORE` or strict breaking).
  2. Live Post Updating (`edit_message_caption` / `edit_message_text`):
     - When a developing story matches an `event_fingerprint` published within
       `LIVE_UPDATE_WINDOW_HOURS` (default: 2) and `update_count < MAX_UPDATES_PER_POST` (default: 4),
       and adds genuinely new information or a new corroborating source:
       * Appends a timestamped Sorani Kurdish update block (`🔄 نوێکرایەوە (HH:MM): ...` in local TZ)
       * Promotes the header to `🔴 بەپەلە` if it just crossed the multi-source breaking threshold
       * Edits in place via `edit_message_caption` (media) or `edit_message_text` (text)
       * Enforces Telegram limits (<= 1024 media caption, <= 4096 text); falls back cleanly
         to a threaded reply (`reply_to_message_id`) if appending would overflow
       * Gracefully ignores `MessageNotModified` and deleted/uneditable message errors
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import html
import logging
import re
from typing import Any, Optional
from urllib.parse import urlparse

from rapidfuzz import fuzz

import config
from core.importance_ranker import is_strict_breaking
from core.source_verifier import (
    TIER_1,
    TIER_2,
    get_source_tier,
    has_rumor_shield_warning,
    is_official_media_source,
    upgrade_rumor_shield_to_confirmed,
)
from processing.content_formatter import (
    strip_external_urls,
    strip_leading_breaking_prefix,
    upsert_corroboration_badge,
)
from processing.deduplicator import has_country_mismatch, resolve_article_canonical_event_key
from storage.models import Article, PublishedEvent
from storage.utils import dedupe_source_domains, parse_utc_timestamp

logger = logging.getLogger("processing.live_event_updater")

BREAKING_HEADER_BADGE = "🔴 بەپەلە"
MEDIA_CAPTION_LIMIT = 1024
TEXT_MESSAGE_LIMIT = 4096
_FOOTER_DIVIDER = "\n━━━━━━━━━━━━━━━"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NUMBERS_RE = re.compile(r"\b\d[\d,\.]*\b")
_MATERIAL_UPDATE_CUE_RE = re.compile(
    r"(?:کوژراو|بریندار|قوربانی|ئاگربەست|بەرزبووەوە|پشتڕاست|ڕەتیکردەوە|وەڵامی|"
    r"دەستگیر|لێکۆڵینەوە|هێرش|مووشەک|بەیاننامە|فەرمی|"
    r"killed|wounded|injured|death\s+toll|toll\s+rises|confirmed|denied|ceasefire|"
    r"retaliat|arrest|statement|official)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BreakingEvaluation:
    """Result of Breaking News tiering evaluation."""

    is_breaking: bool
    reason: str
    independent_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class LiveUpdateResult:
    """Outcome of attempting an in-place live update (or overflow reply)."""

    handled: bool
    action: str  # edited_in_place | overflow_reply | not_modified | skipped | error
    message_id: Optional[int] = None
    promoted_to_breaking: bool = False
    reason: str = ""


def extract_source_domain(url: str = "", source_name: str = "") -> str:
    """
    Extract a normalized independent source identifier from URL or source name.
    For Telegram channels (`t.me/{channel}/...`) or X (`x.com/{handle}/...`),
    includes the channel/handle so two distinct channels count as independent sources.
    """
    raw_url = (url or "").strip()
    if raw_url:
        try:
            parsed = urlparse(raw_url)
            host = (parsed.hostname or "").lower().rstrip(".")
            for prefix in ("www.", "m.", "mobile."):
                if host.startswith(prefix) and len(host) > len(prefix) + 3:
                    host = host[len(prefix):]
            if host in ("t.me", "telegram.me", "x.com", "twitter.com"):
                parts = [p for p in (parsed.path or "").split("/") if p]
                if parts:
                    return f"{host}/{parts[0].lower()}"
            if host:
                return host
        except Exception:
            pass
    clean_name = re.sub(r"\s+", " ", (source_name or "").strip().lower())
    return clean_name or "unknown"


def is_trusted_source(source_name: str = "", url: str = "") -> bool:
    """Return True if the source is Tier-1/Tier-2, official media, or high credibility."""
    tier = get_source_tier(source_name)
    if tier in (TIER_1, TIER_2):
        return True
    if is_official_media_source(source_name, url):
        return True
    cred = config.SOURCE_CREDIBILITY.get((source_name or "").strip().lower(), 0.0)
    return cred >= 0.70


def is_tier1_source(source_name: str = "") -> bool:
    """Return True if the source belongs to Tier-1 global/regional breaking wires."""
    return get_source_tier(source_name) == TIER_1


def format_local_hhmm(
    tz_name: Optional[str] = None,
    now: Optional[datetime] = None,
) -> str:
    """Format local `HH:MM` timestamp in `LIVE_UPDATE_TIMEZONE` (default `Asia/Baghdad`, UTC+3 fallback)."""
    ref = now or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    target_tz = (tz_name or getattr(config, "LIVE_UPDATE_TIMEZONE", "Asia/Baghdad")).strip()
    try:
        from zoneinfo import ZoneInfo

        return ref.astimezone(ZoneInfo(target_tz)).strftime("%H:%M")
    except Exception:
        # Windows environments without tzdata fall back cleanly to Asia/Baghdad UTC+3
        return ref.astimezone(timezone(timedelta(hours=3))).strftime("%H:%M")


def promote_text_to_breaking(text: str) -> str:
    """
    Promote a formatted HTML post/caption header to include `🔴 بەپەلە | ` AT MOST ONCE.
    Strips any pre-existing `بەپەلە |` / `عاجل |` inside `<b>...</b>` so promoting
    never produces `🔴 بەپەلە | بەپەلە | ...`, and cleanly places any leading country
    flag prefix directly after `🔴 بەپەلە | `.
    """
    if not text:
        return ""
    bold_match = re.search(r"<b>(.*?)</b>", text, flags=re.DOTALL)
    if bold_match:
        prefix_before = text[: bold_match.start()]
        inner_raw = bold_match.group(1)
        inner_unescaped = html.unescape(inner_raw)
        # Preserve any leading flag prefix positioned before <b>...</b> (e.g. `🇰🇵🇺🇸🇰🇷 <b>...</b>`)
        lead_flags_match = re.match(
            r"^\s*((?:[\U0001F1E6-\U0001F1FF]{2})+)\s*$",
            prefix_before,
        )
        inner_clean = strip_leading_breaking_prefix(inner_unescaped)
        if lead_flags_match:
            flags_str = lead_flags_match.group(1)
            new_bold = f"<b>{BREAKING_HEADER_BADGE} | {flags_str} {html.escape(inner_clean, quote=False)}</b>"
            return f"{new_bold}{text[bold_match.end():]}"
        new_bold = f"<b>{BREAKING_HEADER_BADGE} | {html.escape(inner_clean, quote=False)}</b>"
        return f"{prefix_before}{new_bold}{text[bold_match.end():]}"
    if BREAKING_HEADER_BADGE in text:
        return text
    cleaned_plain = strip_leading_breaking_prefix(text)
    return f"<b>{BREAKING_HEADER_BADGE}</b>\n{cleaned_plain}"


def build_live_update_block(
    update_text: str,
    *,
    source_name: str = "",
    tz_name: Optional[str] = None,
    now: Optional[datetime] = None,
) -> str:
    """Build a concise timestamped Sorani Kurdish update block (`🔄 نوێکرایەوە (HH:MM): ...`)."""
    hhmm = format_local_hhmm(tz_name=tz_name, now=now)
    clean_body = strip_leading_breaking_prefix(
        strip_external_urls(re.sub(r"\s+", " ", (update_text or "").strip()))
    )
    if len(clean_body) > 220:
        cut = clean_body[:220]
        last_dot = max(cut.rfind("."), cut.rfind("؟"), cut.rfind("!"))
        if last_dot >= 60:
            clean_body = cut[: last_dot + 1].strip()
        else:
            last_sp = cut.rfind(" ")
            clean_body = (cut[:last_sp] if last_sp >= 60 else cut).strip() + "."
    escaped_body = html.escape(clean_body, quote=False)
    src = (source_name or "").strip()
    src_suffix = f" ({html.escape(src, quote=False)})" if src and src.lower() not in clean_body.lower() else ""
    return f"\n\n🔄 <b>نوێکرایەوە ({hhmm}):</b> {escaped_body}{src_suffix}"


def compose_updated_message(
    existing_text: str,
    update_block: str,
    *,
    promote_breaking: bool = False,
    has_media: bool = True,
    source_count: int = 0,
) -> tuple[Optional[str], bool]:
    """
    Combine `existing_text` with `update_block` (and optional Breaking promotion +
    DB-backed corroboration trust badge) while strictly enforcing Telegram's
    character limits (`1024` for media captions, `4096` for text).
    Returns `(new_text, overflowed)`. When `overflowed` is True, `new_text` is None so
    the caller can post the update cleanly as a threaded reply instead of failing.
    """
    limit = MEDIA_CAPTION_LIMIT if has_media else TEXT_MESSAGE_LIMIT
    base = promote_text_to_breaking(existing_text) if promote_breaking else (existing_text or "")
    if source_count >= 2:
        if has_rumor_shield_warning(base) or "پشتڕاستکرایەوە لەلایەن" in base:
            base = upgrade_rumor_shield_to_confirmed(base, source_count)
        else:
            base = upsert_corroboration_badge(base, source_count)

    divider_idx = base.find(_FOOTER_DIVIDER)
    if divider_idx != -1:
        candidate = f"{base[:divider_idx]}{update_block}{base[divider_idx:]}"
    else:
        candidate = f"{base}{update_block}"

    if len(candidate) <= limit:
        return candidate, False
    return None, True


def has_genuine_new_information(
    article: Article,
    published_event: PublishedEvent,
) -> tuple[bool, str]:
    """
    Check whether `article` adds genuinely new factual information OR a new independent
    corroborating source relative to `published_event` (filtering out rephrased duplicates).
    """
    domain = extract_source_domain(article.original_url, article.source_name)
    existing_domains = {d.strip().lower() for d in (published_event.source_domains or []) if d.strip()}
    is_new_source = bool(domain and domain != "unknown" and domain not in existing_domains)

    incoming_text = " ".join(
        part.strip()
        for part in (
            article.translated_summary or article.original_summary or "",
            article.translated_title or article.original_title or "",
        )
        if part and part.strip()
    )
    existing_plain = _HTML_TAG_RE.sub(" ", published_event.rendered_text or "")
    existing_plain = re.sub(r"\s+", " ", existing_plain).strip()

    if not incoming_text:
        return (is_new_source, "new_corroborating_source" if is_new_source else "empty_incoming_text")

    if not existing_plain:
        return True, "new_corroborating_source" if is_new_source else "new_details"

    similarity = fuzz.token_set_ratio(incoming_text.lower(), existing_plain.lower())
    existing_nums = set(_NUMBERS_RE.findall(existing_plain))
    incoming_nums = set(_NUMBERS_RE.findall(incoming_text))
    has_new_numbers = bool(incoming_nums - existing_nums)
    has_material_cue = bool(_MATERIAL_UPDATE_CUE_RE.search(incoming_text))

    if is_new_source:
        return True, "new_corroborating_source"
    if has_new_numbers and similarity < 92:
        return True, "new_quantitative_update"
    if similarity < 75 and (has_material_cue or len(incoming_text) >= 40):
        return True, "new_factual_development"
    return False, f"rephrased_duplicate(sim={similarity:.0f})"


class LivePostUpdater:
    """
    Coordinates Breaking News tiering (`🔴 بەپەلە`) and Live In-Place Post Updating
    (`edit_message_caption` / `edit_message_text` with overflow fallback to threaded reply).
    """

    def __init__(
        self,
        *,
        breaking_min_sources: Optional[int] = None,
        breaking_window_minutes: Optional[int] = None,
        breaking_tier1_min_score: Optional[float] = None,
        live_update_window_hours: Optional[float] = None,
        breaking_edit_window_minutes: Optional[int] = None,
        max_updates_per_post: Optional[int] = None,
        timezone_name: Optional[str] = None,
    ) -> None:
        self._breaking_min_sources = max(
            2,
            int(
                getattr(config, "BREAKING_MIN_SOURCES", 2)
                if breaking_min_sources is None
                else breaking_min_sources
            ),
        )
        self._breaking_window_minutes = max(
            1,
            int(
                getattr(config, "BREAKING_WINDOW_MINUTES", 15)
                if breaking_window_minutes is None
                else breaking_window_minutes
            ),
        )
        self._breaking_tier1_min_score = float(
            getattr(config, "BREAKING_TIER1_MIN_SCORE", 9.0)
            if breaking_tier1_min_score is None
            else breaking_tier1_min_score
        )
        self._live_update_window_hours = max(
            0.25,
            float(
                getattr(config, "LIVE_UPDATE_WINDOW_HOURS", 2.0)
                if live_update_window_hours is None
                else live_update_window_hours
            ),
        )
        # Only enforce the tight breaking edit window when explicitly set or when
        # live_update_window_hours wasn't overridden by a caller/test.
        if breaking_edit_window_minutes is not None:
            self._breaking_edit_window_minutes: Optional[int] = max(1, int(breaking_edit_window_minutes))
        elif live_update_window_hours is None:
            self._breaking_edit_window_minutes = max(
                5, int(getattr(config, "LIVE_UPDATE_BREAKING_WINDOW_MINUTES", 30) or 30)
            )
        else:
            self._breaking_edit_window_minutes = None
        self._max_updates_per_post = max(
            1,
            int(
                getattr(config, "MAX_UPDATES_PER_POST", 3)
                if max_updates_per_post is None
                else max_updates_per_post
            ),
        )
        self._timezone_name = (
            getattr(config, "LIVE_UPDATE_TIMEZONE", "Asia/Baghdad")
            if timezone_name is None
            else timezone_name
        )
        # In-memory sighting window: fingerprint -> {domain: seen_datetime_utc}
        self._recent_sightings: dict[str, dict[str, datetime]] = {}

    def record_source_sighting(
        self,
        event_fingerprint: str,
        domain: str,
        *,
        now: Optional[datetime] = None,
    ) -> tuple[str, ...]:
        """Record a trusted source sighting for `event_fingerprint` and return active domains within window."""
        if not event_fingerprint or not domain:
            return ()
        ref = now or datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        cutoff = ref - timedelta(minutes=self._breaking_window_minutes)
        bucket = self._recent_sightings.setdefault(event_fingerprint, {})
        bucket[domain.strip().lower()] = ref
        # Prune sightings older than breaking window
        active = {d: ts for d, ts in bucket.items() if ts >= cutoff}
        self._recent_sightings[event_fingerprint] = active
        return tuple(sorted(active.keys()))

    def evaluate_breaking_status(
        self,
        article: Article,
        *,
        published_event: Optional[PublishedEvent] = None,
        now: Optional[datetime] = None,
    ) -> BreakingEvaluation:
        """
        Evaluate whether `article` / event qualifies for Breaking News (`🔴 بەپەلە`):
          a) >= `BREAKING_MIN_SOURCES` independent trusted sources within `BREAKING_WINDOW_MINUTES`, OR
          b) Tier-1 source triggers high-urgency breaking score/threshold.
        """
        ref = now or datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)

        fp = article.event_fingerprint or article.compute_event_fingerprint()
        canonical_key = resolve_article_canonical_event_key(article)
        identity_key = canonical_key or fp
        domain = extract_source_domain(article.original_url, article.source_name)
        trusted = is_trusted_source(article.source_name, article.original_url)

        active_sources: set[str] = set()
        if trusted and domain != "unknown":
            active_sources.update(self.record_source_sighting(identity_key, domain, now=ref))
            if canonical_key and canonical_key != fp:
                active_sources.update(self.record_source_sighting(fp, domain, now=ref))

        # Include previously published source domains if published within BREAKING_WINDOW_MINUTES
        if published_event is not None:
            pub_dt = parse_utc_timestamp(published_event.published_at)
            if pub_dt is not None and (ref - pub_dt).total_seconds() <= self._breaking_window_minutes * 60:
                for prev_dom in published_event.source_domains or []:
                    if prev_dom:
                        active_sources.add(prev_dom.strip().lower())

        # Criterion A: Multi-source trusted corroboration within window
        if len(active_sources) >= self._breaking_min_sources:
            return BreakingEvaluation(
                is_breaking=True,
                reason=f"multi_source_corroboration({len(active_sources)}>={self._breaking_min_sources})",
                independent_sources=tuple(sorted(active_sources)),
            )

        # Criterion B: Tier-1 high-urgency trigger
        score = float(getattr(article, "importance_score", 0.0) or 0.0)
        if is_tier1_source(article.source_name) and (
            score >= self._breaking_tier1_min_score or is_strict_breaking(article)
        ):
            return BreakingEvaluation(
                is_breaking=True,
                reason=f"tier1_high_urgency(score={score:.1f})",
                independent_sources=tuple(sorted(active_sources)),
            )

        return BreakingEvaluation(
            is_breaking=False,
            reason="normal_priority",
            independent_sources=tuple(sorted(active_sources)),
        )

    async def try_apply_live_update(
        self,
        article: Article,
        db: Any,
        publisher: Any,
        *,
        now: Optional[datetime] = None,
    ) -> LiveUpdateResult:
        """
        Check if `article` matches a recently published event (`LIVE_UPDATE_WINDOW_HOURS`)
        and, if eligible, edit the existing Telegram post in place (or send a threaded
        reply on character-limit overflow).
        """
        if not getattr(config, "ENABLE_LIVE_POST_UPDATES", True):
            return LiveUpdateResult(False, "skipped", reason="live_updates_disabled")
        if not hasattr(db, "get_published_event"):
            return LiveUpdateResult(False, "skipped", reason="storage_unsupported")

        fp = article.event_fingerprint or article.compute_event_fingerprint()
        canonical_key = resolve_article_canonical_event_key(article)
        published_event: Optional[PublishedEvent] = await db.get_published_event(fp)
        if (
            (not isinstance(published_event, PublishedEvent) or not published_event.telegram_message_id)
            and canonical_key
            and hasattr(db, "get_published_event_by_canonical_key")
        ):
            candidate_ev = await db.get_published_event_by_canonical_key(
                canonical_key, hours=self._live_update_window_hours
            )
            if isinstance(candidate_ev, PublishedEvent) and candidate_ev.telegram_message_id:
                published_event = candidate_ev
        if not isinstance(published_event, PublishedEvent) or not published_event.telegram_message_id:
            return LiveUpdateResult(False, "skipped", reason="no_matching_published_event")

        if has_country_mismatch(article, published_event):
            logger.info(
                "[THREAD GUARD] Blocked cross-country live update/reply against published msg_id=%s",
                published_event.telegram_message_id,
            )
            return LiveUpdateResult(False, "skipped", reason="country_mismatch")

        # Never collapse a video update into an in-place text/caption edit; anchor it as a threaded send_video reply.
        if (getattr(article, "video_url", None) or "").strip():
            if getattr(article, "thread_root_message_id", None) is None:
                article.thread_root_message_id = int(published_event.telegram_message_id)
            article.is_thread_update = True
            return LiveUpdateResult(
                False,
                "skipped",
                message_id=published_event.telegram_message_id,
                reason="video_update_requires_send_video",
            )

        ref = now or datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)

        pub_dt = parse_utc_timestamp(published_event.published_at)
        if pub_dt is not None:
            age_hours = (ref - pub_dt).total_seconds() / 3600.0
            if age_hours > self._live_update_window_hours:
                return LiveUpdateResult(False, "skipped", reason="outside_live_update_window")
            # For breaking posts using default config, enforce the tight 30-minute breaking edit window
            breaking_window_min = int(getattr(config, "LIVE_UPDATE_BREAKING_WINDOW_MINUTES", 30) or 30)
            if (
                published_event.is_breaking
                and self._breaking_edit_window_minutes is not None
                and (age_hours * 60.0) > self._breaking_edit_window_minutes
            ):
                return LiveUpdateResult(False, "skipped", reason="outside_breaking_edit_window")

        if published_event.update_count >= self._max_updates_per_post:
            logger.info(
                "Live update cap reached (%d/%d) for event %s; skipping edit.",
                published_event.update_count,
                self._max_updates_per_post,
                fp[:12],
            )
            return LiveUpdateResult(False, "skipped", reason="max_updates_per_post_reached")

        has_new, novelty_reason = has_genuine_new_information(article, published_event)
        if not has_new:
            logger.debug("Skipping live update for %s (%s).", fp[:12], novelty_reason)
            return LiveUpdateResult(False, "skipped", reason=novelty_reason)

        # Evaluate whether this corroborating update promotes the event to Breaking News
        brk_eval = self.evaluate_breaking_status(
            article, published_event=published_event, now=ref
        )
        promoted_breaking = bool(brk_eval.is_breaking and not published_event.is_breaking)

        update_snippet = (
            (article.translated_summary or "").strip()
            or (article.translated_title or "").strip()
            or (article.original_title or "").strip()
        )
        update_block = build_live_update_block(
            update_snippet,
            source_name=article.source_name,
            tz_name=self._timezone_name,
            now=ref,
        )

        chat_id = published_event.telegram_chat_id or getattr(publisher, "_channel_id", "") or config.TELEGRAM_CHANNEL_ID
        new_domains = dedupe_source_domains(published_event.source_domains)
        incoming_domain = extract_source_domain(article.original_url, article.source_name)
        if incoming_domain and incoming_domain != "unknown" and incoming_domain not in new_domains:
            new_domains.append(incoming_domain)

        resolved_canonical_key = published_event.canonical_event_key or canonical_key

        new_text, overflowed = compose_updated_message(
            published_event.rendered_text,
            update_block,
            promote_breaking=(promoted_breaking or published_event.is_breaking),
            has_media=published_event.has_media,
            source_count=len(new_domains),
        )

        if not overflowed and new_text is not None:
            ok, status = await publisher.edit_live_post(
                chat_id=chat_id,
                message_id=published_event.telegram_message_id,
                new_text=new_text,
                has_media=published_event.has_media,
            )
            if status == "not_modified":
                return LiveUpdateResult(
                    handled=True,
                    action="not_modified",
                    message_id=published_event.telegram_message_id,
                    promoted_to_breaking=False,
                    reason="message_not_modified",
                )
            if ok:
                updated_event = PublishedEvent(
                    event_fingerprint=published_event.event_fingerprint,
                    telegram_chat_id=chat_id,
                    telegram_message_id=published_event.telegram_message_id,
                    has_media=published_event.has_media,
                    is_breaking=bool(published_event.is_breaking or promoted_breaking),
                    source_domains=new_domains,
                    update_count=published_event.update_count + 1,
                    rendered_text=new_text,
                    published_at=published_event.published_at,
                    last_updated_at=ref.isoformat(),
                    canonical_event_key=resolved_canonical_key,
                )
                await db.upsert_published_event(updated_event)
                logger.info(
                    "Live post edited in place (msg_id=%d, has_media=%s, updates=%d/%d, sources=%d, promoted_breaking=%s)",
                    published_event.telegram_message_id,
                    published_event.has_media,
                    updated_event.update_count,
                    self._max_updates_per_post,
                    len(new_domains),
                    promoted_breaking,
                )
                return LiveUpdateResult(
                    handled=True,
                    action="edited_in_place",
                    message_id=published_event.telegram_message_id,
                    promoted_to_breaking=promoted_breaking,
                    reason=novelty_reason,
                )
            # Deleted / uneditable message -> gracefully fail without crashing cycle
            logger.warning(
                "Live in-place edit failed for msg_id=%d (%s); not crashing cycle.",
                published_event.telegram_message_id,
                status,
            )
            return LiveUpdateResult(
                handled=False,
                action="error",
                message_id=published_event.telegram_message_id,
                reason=status,
            )

        # Overflow fallback: post update cleanly as a threaded reply (never append external source links)
        reply_prefix = f"<b>{BREAKING_HEADER_BADGE}</b>\n" if promoted_breaking else ""
        reply_text = f"{reply_prefix}{update_block.lstrip()}"

        reply_msg_id = await publisher.send_live_update_reply(
            chat_id=chat_id,
            reply_to_message_id=published_event.telegram_message_id,
            text=reply_text[:TEXT_MESSAGE_LIMIT],
            is_breaking=bool(promoted_breaking or published_event.is_breaking),
        )
        if reply_msg_id is not None:
            updated_event = PublishedEvent(
                event_fingerprint=published_event.event_fingerprint,
                telegram_chat_id=chat_id,
                telegram_message_id=published_event.telegram_message_id,
                has_media=published_event.has_media,
                is_breaking=bool(published_event.is_breaking or promoted_breaking),
                source_domains=new_domains,
                update_count=published_event.update_count + 1,
                rendered_text=published_event.rendered_text,
                published_at=published_event.published_at,
                last_updated_at=ref.isoformat(),
                canonical_event_key=resolved_canonical_key,
            )
            await db.upsert_published_event(updated_event)
            logger.info(
                "Live update overflowed %d-char limit; posted threaded reply msg_id=%d -> root=%d",
                MEDIA_CAPTION_LIMIT if published_event.has_media else TEXT_MESSAGE_LIMIT,
                reply_msg_id,
                published_event.telegram_message_id,
            )
            return LiveUpdateResult(
                handled=True,
                action="overflow_reply",
                message_id=reply_msg_id,
                promoted_to_breaking=promoted_breaking,
                reason="char_limit_overflow_reply",
            )

        return LiveUpdateResult(
            handled=False,
            action="error",
            message_id=published_event.telegram_message_id,
            reason="overflow_reply_failed",
        )
