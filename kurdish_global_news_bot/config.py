"""
Kurdish Global News Bot — Configuration Module

All configurable parameters loaded from environment variables with sane defaults.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
_PROJECT_ROOT = Path(__file__).parent.resolve()
load_dotenv(_PROJECT_ROOT / ".env")


def _bool(val: str | None, default: bool = True) -> bool:
    if val is None:
        return default
    return val.strip().lower() in ("true", "1", "yes")


def _int(val: str | None, default: int) -> int:
    try:
        return int(val) if val else default
    except (ValueError, TypeError):
        return default


def _float(val: str | None, default: float) -> float:
    try:
        return float(val) if val else default
    except (ValueError, TypeError):
        return default


# ═══════════════════════════════════════════════════
# Telegram
# ═══════════════════════════════════════════════════
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHANNEL_ID: str = os.getenv("TELEGRAM_CHANNEL_ID", "")
NOTIFY_DAILY_DIGEST: bool = _bool(os.getenv("NOTIFY_DAILY_DIGEST"), False)

# Optional Telethon (Telegram MTProto API) for read-only channel fetching & lazy HD video download
TG_API_ID: int | None = _int(os.getenv("TG_API_ID"), 0) or None
TG_API_HASH: str = os.getenv("TG_API_HASH", "").strip()
TG_SESSION_STRING: str = os.getenv("TG_SESSION_STRING", "").strip()
TG_MAX_VIDEO_MB: int = max(1, min(48, _int(os.getenv("TG_MAX_VIDEO_MB"), 48)))
# Upper Telethon video size (MB) eligible for FFmpeg compression down below TG_MAX_VIDEO_MB
TG_COMPRESSIBLE_VIDEO_MAX_MB: int = max(
    TG_MAX_VIDEO_MB, min(150, _int(os.getenv("TG_COMPRESSIBLE_VIDEO_MAX_MB"), 100))
)
# Telegram Bot API limit for `send_media_group` (2..10 items per album)
MAX_MEDIA_GROUP_ITEMS: int = max(2, min(10, _int(os.getenv("MAX_MEDIA_GROUP_ITEMS"), 10)))

# Inline Source URL Button UI (disabled by default: published posts display only @KurdishGlobalNews)
ENABLE_INLINE_SOURCE_BUTTON: bool = _bool(os.getenv("ENABLE_INLINE_SOURCE_BUTTON"), False)
ENABLE_TELEGRAM_SOURCE_LINK_BUTTON: bool = _bool(os.getenv("ENABLE_TELEGRAM_SOURCE_LINK_BUTTON"), False)
INLINE_SOURCE_BUTTON_MAX_LABEL_LEN: int = max(
    16, _int(os.getenv("INLINE_SOURCE_BUTTON_MAX_LABEL_LEN"), 36)
)

OFFICIAL_MEDIA_SOURCE_GROUPS: set[str] = {
    "reuters",
    "ap",
    "bbc",
    "france24",
    "dw",
    "aljazeera",
    "centcom",
    "rudaw",
    "kurdistan24",
    "basnews",
    "shafaq",
    "nrt",
}

# ═══════════════════════════════════════════════════
# Private Admin Watchdog & Telemetry Alerts
# ═══════════════════════════════════════════════════
ADMIN_CHAT_ID: str = os.getenv("ADMIN_CHAT_ID", "").strip()
ADMIN_CONFIRM_BEFORE_PUBLISH: bool = _bool(os.getenv("ADMIN_CONFIRM_BEFORE_PUBLISH"), False)
ADMIN_PENDING_POST_TTL_MINUTES: int = max(
    1, min(1440, _int(os.getenv("ADMIN_PENDING_POST_TTL_MINUTES"), 30))
)
ENABLE_ADMIN_WATCHDOG: bool = _bool(os.getenv("ENABLE_ADMIN_WATCHDOG"), True)
WATCHDOG_DAILY_REPORT_HOUR_UTC3: int = max(0, min(23, _int(os.getenv("WATCHDOG_DAILY_REPORT_HOUR_UTC3"), 22)))
WATCHDOG_ALERT_COOLDOWN_MINUTES: int = max(1, _int(os.getenv("WATCHDOG_ALERT_COOLDOWN_MINUTES"), 60))
WATCHDOG_SILENCE_ALERT_HOURS: int = max(1, _int(os.getenv("WATCHDOG_SILENCE_ALERT_HOURS"), 6))
WATCHDOG_SOURCE_FAILURE_THRESHOLD: int = max(1, _int(os.getenv("WATCHDOG_SOURCE_FAILURE_THRESHOLD"), 5))

# ═══════════════════════════════════════════════════
# Discovery & Scheduling
# ═══════════════════════════════════════════════════
NEWS_CHECK_INTERVAL_SECONDS: int = _int(os.getenv("NEWS_CHECK_INTERVAL_SECONDS"), 60)
AUTO_PUBLISH: bool = _bool(os.getenv("AUTO_PUBLISH"), True)

# ═══════════════════════════════════════════════════
# Concurrency
# ═══════════════════════════════════════════════════
MAX_CONCURRENT_SOURCES: int = max(5, _int(os.getenv("MAX_CONCURRENT_SOURCES"), 10))
MAX_CONCURRENT_ARTICLES: int = _int(os.getenv("MAX_CONCURRENT_ARTICLES"), 3)
EVALUATION_CONCURRENCY: int = max(1, min(10, _int(os.getenv("EVALUATION_CONCURRENCY"), 5)))
PRE_SCREEN_IO_TIMEOUT_SECONDS: float = max(
    1.0, min(15.0, _float(os.getenv("PRE_SCREEN_IO_TIMEOUT_SECONDS"), 5.0))
)
EVALUATION_SOFT_TIMEBOX_SECONDS: float = max(
    10.0, _float(os.getenv("EVALUATION_SOFT_TIMEBOX_SECONDS"), 85.0)
)
CYCLE_DEADLINE_SECONDS: float = max(
    60.0, _float(os.getenv("CYCLE_DEADLINE_SECONDS"), 220.0)
)
SOURCE_FETCH_TIMEOUT_SECONDS: float = max(
    3.0, _float(os.getenv("SOURCE_FETCH_TIMEOUT_SECONDS"), 10.0)
)

# ═══════════════════════════════════════════════════
# Importance & Quality
# ═══════════════════════════════════════════════════
MIN_IMPORTANCE_SCORE: float = _float(os.getenv("MIN_IMPORTANCE_SCORE"), 0.4)
MIN_SOURCE_CREDIBILITY: float = _float(os.getenv("MIN_SOURCE_CREDIBILITY"), 0.3)
MIN_GLOBAL_RELEVANCE_SCORE: int = _int(os.getenv("MIN_GLOBAL_RELEVANCE_SCORE"), 7)
# Tiered publication selectivity thresholds (~80-100 high-impact stories/24h)
MIN_TIER1_RELEVANCE_SCORE: float = max(
    1.0, min(10.0, _float(os.getenv("MIN_TIER1_RELEVANCE_SCORE"), 7.5))
)
MIN_TIER2_RELEVANCE_SCORE: float = max(
    1.0, min(10.0, _float(os.getenv("MIN_TIER2_RELEVANCE_SCORE"), 8.5))
)
# Hard & soft volume caps to prevent channel flooding & daily quota burn
MAX_POSTS_PER_24H: int = max(1, _int(os.getenv("MAX_POSTS_PER_24H"), 100))
MAX_POSTS_PER_HOUR: int = max(1, _int(os.getenv("MAX_POSTS_PER_HOUR"), 6))
MAX_EXHAUSTED_FALLBACK_POSTS_PER_HOUR: int = max(
    1, _int(os.getenv("MAX_EXHAUSTED_FALLBACK_POSTS_PER_HOUR"), 2)
)
MAX_POSTS_PER_CYCLE: int = max(1, _int(os.getenv("MAX_POSTS_PER_CYCLE"), 3))
# Night silent mode (Erbil/Baghdad UTC+3): non-breaking posts stay silent between 00:00 and 07:00
NIGHT_SILENT_START_HOUR: int = max(0, min(23, _int(os.getenv("NIGHT_SILENT_START_HOUR"), 0)))
NIGHT_SILENT_END_HOUR: int = max(0, min(23, _int(os.getenv("NIGHT_SILENT_END_HOUR"), 7)))

# ═══════════════════════════════════════════════════
# Feature Toggles
# ═══════════════════════════════════════════════════
ENABLE_IMAGES: bool = _bool(os.getenv("ENABLE_IMAGES"), True)
# Overlay circular KGN corner logo onto photos uploaded via send_media_group albums
BRAND_ALBUM_PHOTO_WATERMARK: bool = _bool(os.getenv("BRAND_ALBUM_PHOTO_WATERMARK"), True)
# Maximum manual admin video size (MB) watermarked in serverless runtime before falling back to file_id
ADMIN_VIDEO_WATERMARK_MAX_MB: int = max(1, min(48, _int(os.getenv("ADMIN_VIDEO_WATERMARK_MAX_MB"), 20)))
# Bounded FFmpeg timeout (seconds) for manual admin video watermarking in serverless webhooks
ADMIN_VIDEO_WATERMARK_TIMEOUT_SECONDS: float = max(
    5.0, min(55.0, _float(os.getenv("ADMIN_VIDEO_WATERMARK_TIMEOUT_SECONDS"), 25.0))
)
# Allow videos/images carrying channel watermarks or corner logos without rejecting them
ALLOW_WATERMARKED_MEDIA: bool = _bool(os.getenv("ALLOW_WATERMARKED_MEDIA"), True)
# Subtle corner watermark branding on uploaded videos (fast ultrafast/crf26/copy-audio with safe fallback)
BRAND_VIDEO_WATERMARK: bool = _bool(os.getenv("BRAND_VIDEO_WATERMARK"), True)
BRAND_WATERMARK_TEXT: str = (
    os.getenv("BRAND_WATERMARK_TEXT", "@KurdishGlobalNews").strip() or "@KurdishGlobalNews"
)
# One-line "📌 بۆچی گرنگە:" context threshold for high-importance news (0 extra API calls)
WHY_IT_MATTERS_MIN_SCORE: float = _float(os.getenv("WHY_IT_MATTERS_MIN_SCORE"), 8.5)
# Breaking Fast-Lane threshold: sort >= 9.5 / CRITICAL to front of batch with 0s pacing delay
BREAKING_FAST_LANE_MIN_SCORE: float = _float(os.getenv("BREAKING_FAST_LANE_MIN_SCORE"), 9.5)
# Minimum substantive characters required when replacing a bare speaker-stub Telegram headline (e.g. "Netanyahu:")
TELEGRAM_MIN_HEADLINE_BODY_CHARS: int = max(15, _int(os.getenv("TELEGRAM_MIN_HEADLINE_BODY_CHARS"), 25))
# Hard Telegram Bot API character limit for photo/video captions
TELEGRAM_CAPTION_MAX_CHARS: int = 1024
# Hard Telegram Bot API character limit for text-only messages
TELEGRAM_MESSAGE_MAX_CHARS: int = 4096
# Maximum translated body characters preserved before fitting inside Telegram's 1,024-char caption budget
TELEGRAM_SUMMARY_MAX_CHARS: int = max(650, min(1000, _int(os.getenv("TELEGRAM_SUMMARY_MAX_CHARS"), 900)))
# Maximum unique country/region flag emojis prepended to a Telegram headline
TELEGRAM_MAX_HEADLINE_FLAGS: int = max(1, min(5, _int(os.getenv("TELEGRAM_MAX_HEADLINE_FLAGS"), 3)))
# Telegram channel providing live Kurdistan/Erbil parallel-market USD/IQD ($100) rate for Morning Briefing
USD_IQD_MARKET_CHANNEL: str = (
    os.getenv("USD_IQD_MARKET_CHANNEL", "bazari_dolaraka").strip().lstrip("@")
    or "bazari_dolaraka"
)
# Sanity bounds for parsed $100 -> IQD parallel market rate (filters ads/phone numbers)
USD_IQD_RATE_MIN_100: int = max(50_000, _int(os.getenv("USD_IQD_RATE_MIN_100"), 120_000))
USD_IQD_RATE_MAX_100: int = max(
    USD_IQD_RATE_MIN_100, _int(os.getenv("USD_IQD_RATE_MAX_100"), 300_000)
)
ENABLE_RSS: bool = _bool(os.getenv("ENABLE_RSS"), True)
ENABLE_DDG: bool = _bool(os.getenv("ENABLE_DDG"), True)
ENABLE_GDELT: bool = _bool(os.getenv("ENABLE_GDELT"), True)
ENABLE_TELEGRAM: bool = _bool(os.getenv("ENABLE_TELEGRAM"), True)
ENABLE_TRANSLATION_FALLBACK: bool = _bool(os.getenv("ENABLE_TRANSLATION_FALLBACK"), True)
# Hard-ban raw Google Translate from publishing (LLM-only policy: Gemini -> OpenRouter)
ALLOW_GOOGLE_TRANSLATE_PUBLISH: bool = _bool(os.getenv("ALLOW_GOOGLE_TRANSLATE_PUBLISH"), False)
ENABLE_LOCAL_LLM: bool = _bool(os.getenv("ENABLE_LOCAL_LLM"), False)

# ═══════════════════════════════════════════════════
# Cloud Deployment & Health Web Server
# ═══════════════════════════════════════════════════
PORT: int = _int(os.getenv("PORT"), 10000)

# ═══════════════════════════════════════════════════
# Gemini AI Engine (Primary Classification, Translation & Summarization)
# ═══════════════════════════════════════════════════
def _load_gemini_keys() -> list[str]:
    """Load & deduplicate comma-separated keys from GEMINI_API_KEYS and GEMINI_API_KEY."""
    raw_combined = ",".join(
        part
        for part in (os.getenv("GEMINI_API_KEYS", ""), os.getenv("GEMINI_API_KEY", ""))
        if part
    )
    keys: list[str] = []
    seen: set[str] = set()
    for item in raw_combined.split(","):
        key = item.strip()
        if key and key not in seen:
            keys.append(key)
            seen.add(key)
    return keys


GEMINI_API_KEYS: list[str] = _load_gemini_keys()
GEMINI_API_KEY: str = ",".join(GEMINI_API_KEYS)
ENABLE_GEMINI_PROOFREAD: bool = _bool(os.getenv("ENABLE_GEMINI_PROOFREAD"), True)
DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"
GEMINI_SUPPORTED_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
)
_DEPRECATED_GEMINI_MODEL_UPGRADES: dict[str, str] = {
    # Workflow env may still pin gemini-3.8-flash; lite is faster/cheaper for
    # translation+ranks within the 15-min freshness window.
    "gemini-3.8-flash": DEFAULT_GEMINI_MODEL,
    "gemini-2.5-flash": DEFAULT_GEMINI_MODEL,
    "gemini-2.5-flash-preview": DEFAULT_GEMINI_MODEL,
    "gemini-2.5-flash-lite": DEFAULT_GEMINI_MODEL,
    "gemini-2.0-flash": DEFAULT_GEMINI_MODEL,
    "gemini-2.0-flash-lite": DEFAULT_GEMINI_MODEL,
    "gemini-1.5-flash": DEFAULT_GEMINI_MODEL,
    "gemini-1.5-pro": DEFAULT_GEMINI_MODEL,
}


def resolve_gemini_model_name(
    raw_model: str | None,
    default: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """Normalize Gemini model ID and auto-upgrade retired 1.5/2.0/2.5 defaults to 3.5-flash-lite."""
    cleaned = (raw_model or "").strip()
    if not cleaned:
        return default
    upgraded = _DEPRECATED_GEMINI_MODEL_UPGRADES.get(cleaned.lower())
    if upgraded:
        logging.getLogger("config").warning(
            "Upgrading deprecated Gemini model '%s' -> '%s' to prevent HTTP 404.",
            cleaned,
            upgraded,
        )
        return upgraded
    return cleaned


def resolve_default_gemini_model(
    gemini_model_env: str | None = None,
    llm_model_env: str | None = None,
    llm_base_url_env: str | None = None,
    default: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """Resolve primary Gemini model: GEMINI_MODEL -> Gemini-compatible LLM_MODEL -> gemini-3.5-flash-lite."""
    raw_gemini = (gemini_model_env or "").strip()
    if raw_gemini:
        return resolve_gemini_model_name(raw_gemini, default)
    raw_llm = (llm_model_env or "").strip()
    raw_base = (llm_base_url_env or "").strip()
    if raw_llm and not raw_base:
        return resolve_gemini_model_name(raw_llm, default)
    return default


GEMINI_FALLBACK_MODEL: str = resolve_gemini_model_name(
    os.getenv("GEMINI_FALLBACK_MODEL"),
    DEFAULT_GEMINI_MODEL,
)
GEMINI_MODEL: str = resolve_default_gemini_model(
    os.getenv("GEMINI_MODEL"),
    os.getenv("LLM_MODEL"),
    os.getenv("LLM_BASE_URL"),
    DEFAULT_GEMINI_MODEL,
)
MAX_GEMINI_CANDIDATES_PER_CYCLE: int = _int(os.getenv("MAX_GEMINI_CANDIDATES_PER_CYCLE"), 12)
GEMINI_RANK_BATCH_SIZE: int = max(1, min(15, _int(os.getenv("GEMINI_RANK_BATCH_SIZE"), 12)))
GEMINI_KEY_COOLDOWN_SECONDS: float = _float(os.getenv("GEMINI_KEY_COOLDOWN_SECONDS"), 60.0)
GEMINI_QUOTA_COOLDOWN_SECONDS: float = _float(os.getenv("GEMINI_QUOTA_COOLDOWN_SECONDS"), 300.0)
GEMINI_REQUEST_PACING_SECONDS: float = _float(os.getenv("GEMINI_REQUEST_PACING_SECONDS"), 0.5)

# ═══════════════════════════════════════════════════
# OpenRouter Kurdish-Optimized Free Fallback Engine
# ═══════════════════════════════════════════════════
_INITIAL_OPENROUTER_ENV: tuple[str, str] = (
    os.getenv("OPENROUTER_API_KEYS", ""),
    os.getenv("OPENROUTER_API_KEY", ""),
)


def _load_openrouter_keys(
    raw_keys_env: str | None = None,
    raw_key_env: str | None = None,
) -> list[str]:
    """Load & deduplicate comma-separated keys from OPENROUTER_API_KEYS and OPENROUTER_API_KEY."""
    k_multi = os.getenv("OPENROUTER_API_KEYS", "") if raw_keys_env is None else raw_keys_env
    k_single = os.getenv("OPENROUTER_API_KEY", "") if raw_key_env is None else raw_key_env
    raw_combined = ",".join(part for part in (k_multi, k_single) if part)
    keys: list[str] = []
    seen: set[str] = set()
    for item in raw_combined.split(","):
        key = item.strip()
        if key and key not in seen:
            keys.append(key)
            seen.add(key)
    return keys


OPENROUTER_API_KEYS: list[str] = _load_openrouter_keys()
OPENROUTER_API_KEY: str = ",".join(OPENROUTER_API_KEYS)
_INITIAL_OPENROUTER_API_KEY: str = OPENROUTER_API_KEY


def resolve_openrouter_api_key() -> str:
    """
    Resolve active OpenRouter API key(s) honoring both runtime `os.environ` updates
    (e.g. `monkeypatch.setenv`) and direct `config.OPENROUTER_API_KEY` overrides.
    """
    current_env = (
        os.getenv("OPENROUTER_API_KEYS", ""),
        os.getenv("OPENROUTER_API_KEY", ""),
    )
    cfg_val = (OPENROUTER_API_KEY or "").strip()
    if not cfg_val and OPENROUTER_API_KEYS:
        cfg_val = ",".join(k.strip() for k in OPENROUTER_API_KEYS if str(k).strip())

    if cfg_val != _INITIAL_OPENROUTER_API_KEY:
        return cfg_val
    if current_env != _INITIAL_OPENROUTER_ENV:
        return ",".join(_load_openrouter_keys(current_env[0], current_env[1]))
    return cfg_val
ENABLE_OPENROUTER_FALLBACK: bool = _bool(os.getenv("ENABLE_OPENROUTER_FALLBACK"), True)
OPENROUTER_BASE_URL: str = os.getenv(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1/chat/completions"
).strip()
OPENROUTER_APP_URL: str = os.getenv(
    "OPENROUTER_APP_URL", "https://github.com/aramtayar7-dev/kurdish-global-news"
).strip()
OPENROUTER_APP_TITLE: str = os.getenv(
    "OPENROUTER_APP_TITLE", "Kurdish Global News Bot"
).strip()

# Priority-ordered Central Kurdish (Sorani)-capable free models on OpenRouter
# Retired `:free` tags returning HTTP 404 are excluded; `openrouter/free` dynamically routes to active free models.
_STALE_OPENROUTER_FREE_MODELS: frozenset[str] = frozenset({
    "deepseek/deepseek-chat-v3-0324:free",
    "qwen/qwen3-235b-a22b:free",
    "deepseek/deepseek-r1:free",
    "google/gemini-2.0-flash-exp:free",
})
_DEFAULT_OPENROUTER_MODELS: list[str] = [
    "google/gemma-3-27b-it:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "openrouter/free",
]
_DEFAULT_OPENROUTER_TRANSLATOR_MODELS: list[str] = [
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-3-27b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "openrouter/free",
]

_raw_or_models = os.getenv("OPENROUTER_MODELS", "")
if _raw_or_models.strip():
    _parsed_or_models = [
        m.strip()
        for m in _raw_or_models.split(",")
        if m.strip() and m.strip() not in _STALE_OPENROUTER_FREE_MODELS
    ]
    if "openrouter/free" not in _parsed_or_models:
        _parsed_or_models.append("openrouter/free")
    OPENROUTER_KURDISH_FREE_MODELS: list[str] = _parsed_or_models or list(_DEFAULT_OPENROUTER_MODELS)
    OPENROUTER_TRANSLATOR_FREE_MODELS: list[str] = _parsed_or_models or list(_DEFAULT_OPENROUTER_TRANSLATOR_MODELS)
else:
    OPENROUTER_KURDISH_FREE_MODELS = list(_DEFAULT_OPENROUTER_MODELS)
    OPENROUTER_TRANSLATOR_FREE_MODELS = list(_DEFAULT_OPENROUTER_TRANSLATOR_MODELS)

# Optional Groq Support
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()

# ═══════════════════════════════════════════════════
# Tiered Sorani LLM Translator, Glossary & SQLite Cache
# ═══════════════════════════════════════════════════
# Always on: a stale repo variable (vars.LLM_TRANSLATOR_ENABLED=false) must not
# silently disable Gemini translation and force the rate-limited fallback.
LLM_TRANSLATOR_ENABLED: bool = True
# Provider mode: "auto" (OpenAI-compatible if LLM_BASE_URL set, else Gemini), "gemini", or "openai"
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto"
LLM_API_KEY: str = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "").strip()
_raw_llm_model = os.getenv("LLM_MODEL", "").strip()
LLM_MODEL: str = (
    (_raw_llm_model or GEMINI_MODEL)
    if LLM_BASE_URL
    else resolve_gemini_model_name(_raw_llm_model, GEMINI_MODEL)
)
LLM_TRANSLATOR_TIMEOUT_SECONDS: float = max(
    3.0, min(120.0, _float(os.getenv("LLM_TRANSLATOR_TIMEOUT_SECONDS"), 20.0))
)
LLM_TRANSLATION_MAX_RETRIES: int = max(
    0, min(3, _int(os.getenv("LLM_TRANSLATION_MAX_RETRIES"), 1))
)
TRANSLATION_CONCURRENCY: int = max(1, min(16, _int(os.getenv("TRANSLATION_CONCURRENCY"), 2)))
TRANSLATION_CACHE_ENABLED: bool = _bool(os.getenv("TRANSLATION_CACHE_ENABLED"), True)
TRANSLATION_CACHE_TTL_HOURS: float = max(
    1.0, _float(os.getenv("TRANSLATION_CACHE_TTL_HOURS"), 168.0)
)
TRANSLATION_CACHE_PATH: str = (
    os.getenv("TRANSLATION_CACHE_PATH", "").strip()
    or os.getenv("DATABASE_PATH", str(_PROJECT_ROOT / "data" / "news_bot.db"))
)
# Optional JSON object extending/overriding built-in Sorani newsroom glossary terms
TRANSLATION_GLOSSARY_OVERRIDES: str = os.getenv("TRANSLATION_GLOSSARY_OVERRIDES", "").strip()

# Branding & Card Generation
_RAW_CHANNEL_HANDLE: str = os.getenv("CHANNEL_HANDLE", "").strip()
_TG_HANDLE_FALLBACK: str = (
    TELEGRAM_CHANNEL_ID.strip()
    if TELEGRAM_CHANNEL_ID.strip().startswith("@")
    and TELEGRAM_CHANNEL_ID.strip() != "@your_channel_id_here"
    else ""
)
CHANNEL_HANDLE: str = _RAW_CHANNEL_HANDLE or _TG_HANDLE_FALLBACK or "@KurdishGlobalNews"
ASSETS_DIR: Path = _PROJECT_ROOT / "assets"
BACKGROUNDS_DIR: Path = ASSETS_DIR / "backgrounds"
ENABLE_SMART_BACKGROUNDS: bool = _bool(os.getenv("ENABLE_SMART_BACKGROUNDS"), False)
CARD_WIDTH: int = 1280
CARD_HEIGHT: int = 720

# ═══════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()

# ═══════════════════════════════════════════════════
# Database (SQLite default; Supabase PostgREST when SUPABASE_URL + SUPABASE_KEY are set)
# ═══════════════════════════════════════════════════
DATABASE_PATH: str = os.getenv("DATABASE_PATH", str(_PROJECT_ROOT / "data" / "news_bot.db"))
SUPABASE_URL: str = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY: str = os.getenv("SUPABASE_KEY", "").strip()
TELEGRAM_WEBHOOK_SECRET: str = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()

# Admin webhook bounded Supabase persistence timeouts & retries
ADMIN_DB_CONNECT_TIMEOUT_SECONDS: float = max(
    1.0, min(15.0, _float(os.getenv("ADMIN_DB_CONNECT_TIMEOUT_SECONDS"), 4.0))
)
ADMIN_DB_READ_TIMEOUT_SECONDS: float = max(
    1.0, min(20.0, _float(os.getenv("ADMIN_DB_READ_TIMEOUT_SECONDS"), 6.0))
)
ADMIN_DB_OPERATION_TIMEOUT_SECONDS: float = max(
    1.0, min(25.0, _float(os.getenv("ADMIN_DB_OPERATION_TIMEOUT_SECONDS"), 8.0))
)
ADMIN_DB_MAX_RETRIES: int = max(1, min(3, _int(os.getenv("ADMIN_DB_MAX_RETRIES"), 2)))

# Database Retention & Automatic Pruning TTLs (<= 0 disables pruning for that table)
SYSTEM_LOGS_TTL_DAYS: int = _int(os.getenv("SYSTEM_LOGS_TTL_DAYS"), 14)
SKIPPED_URLS_TTL_DAYS: int = _int(os.getenv("SKIPPED_URLS_TTL_DAYS"), 7)
TRANSLATION_CACHE_TTL_DAYS: int = _int(os.getenv("TRANSLATION_CACHE_TTL_DAYS"), 7)
RETENTION_PRUNE_INTERVAL_HOURS: float = max(
    1.0, _float(os.getenv("RETENTION_PRUNE_INTERVAL_HOURS"), 6.0)
)

# ═══════════════════════════════════════════════════
# Article Filtering & Recency
# ═══════════════════════════════════════════════════
# Source fetch window aligned with the 15-min publish rule: fetching 3h of
# backlog after an outage floods discovery with stale items that can never publish.
MAX_ARTICLE_AGE_HOURS: float = min(0.25, float(os.getenv("MAX_ARTICLE_AGE_HOURS", "0.25")))
# Hard cap 15 (user rule): never publish news older than 15 minutes,
# even if a stale workflow env still sets a larger value.
MAX_ARTICLE_AGE_MINUTES: int = min(15, _int(os.getenv("MAX_ARTICLE_AGE_MINUTES"), 15))
MIN_ARTICLE_DETAIL_CHARS: int = max(55, _int(os.getenv("MIN_ARTICLE_DETAIL_CHARS"), 160))
TELEGRAM_MIN_ARTICLE_DETAIL_CHARS: int = max(15, _int(os.getenv("TELEGRAM_MIN_ARTICLE_DETAIL_CHARS"), 55))
TELEGRAM_VIDEO_MIN_DETAIL_CHARS: int = max(20, _int(os.getenv("TELEGRAM_VIDEO_MIN_DETAIL_CHARS"), 30))
DEDUP_WINDOW_HOURS: int = _int(os.getenv("DEDUP_WINDOW_HOURS"), 12)
DEDUP_HISTORY_HOURS: int = _int(os.getenv("DEDUP_HISTORY_HOURS"), 72)
# Minimum normalized text similarity for in-batch multi-channel OSINT clustering
DEDUP_IN_BATCH_SIMILARITY_THRESHOLD: float = max(
    0.45, min(0.95, _float(os.getenv("DEDUP_IN_BATCH_SIMILARITY_THRESHOLD"), 0.68))
)
# Minimum distinct specific signals (entity, number, place, or action) before merging stories
DEDUP_MIN_SPECIFIC_SIGNALS: int = max(2, _int(os.getenv("DEDUP_MIN_SPECIFIC_SIGNALS"), 2))
# High lexical similarity threshold allowing match even without 2 distinct concept anchors
DEDUP_HIGH_TEXT_SIMILARITY_THRESHOLD: float = max(
    0.65, min(0.98, _float(os.getenv("DEDUP_HIGH_TEXT_SIMILARITY_THRESHOLD"), 0.80))
)

# ═══════════════════════════════════════════════════
# Live Event Threading (Reply-based Material Updates)
# ═══════════════════════════════════════════════════
ENABLE_LIVE_EVENT_THREADING: bool = _bool(os.getenv("ENABLE_LIVE_EVENT_THREADING"), True)
EVENT_THREAD_WINDOW_HOURS: int = _int(os.getenv("EVENT_THREAD_WINDOW_HOURS"), 24)
THREAD_UPDATE_COOLDOWN_MINUTES: int = _int(os.getenv("THREAD_UPDATE_COOLDOWN_MINUTES"), 20)
MAX_UPDATES_PER_THREAD: int = _int(os.getenv("MAX_UPDATES_PER_THREAD"), 3)

# ═══════════════════════════════════════════════════
# Breaking News Tiering & Live In-Place Post Updating
# ═══════════════════════════════════════════════════
ENABLE_LIVE_POST_UPDATES: bool = _bool(os.getenv("ENABLE_LIVE_POST_UPDATES"), True)
BREAKING_MIN_SOURCES: int = max(2, _int(os.getenv("BREAKING_MIN_SOURCES"), 2))
BREAKING_WINDOW_MINUTES: int = max(1, _int(os.getenv("BREAKING_WINDOW_MINUTES"), 15))
BREAKING_TIER1_MIN_SCORE: float = max(
    5.0, min(10.0, _float(os.getenv("BREAKING_TIER1_MIN_SCORE"), 9.0))
)
LIVE_UPDATE_WINDOW_HOURS: float = max(
    0.25, _float(os.getenv("LIVE_UPDATE_WINDOW_HOURS"), 2.0)
)
LIVE_UPDATE_BREAKING_WINDOW_MINUTES: int = max(
    5, _int(os.getenv("LIVE_UPDATE_BREAKING_WINDOW_MINUTES"), 30)
)
MAX_UPDATES_PER_POST: int = max(1, _int(os.getenv("MAX_UPDATES_PER_POST"), 3))
LIVE_UPDATE_TIMEZONE: str = (
    os.getenv("LIVE_UPDATE_TIMEZONE", "Asia/Baghdad").strip() or "Asia/Baghdad"
)

# ═══════════════════════════════════════════════════
# Auto-Pinned Live Crisis Tracker (stored in bot_state JSON)
# ═══════════════════════════════════════════════════
ENABLE_CRISIS_TRACKER: bool = _bool(os.getenv("ENABLE_CRISIS_TRACKER"), True)
CRISIS_TRACKER_MIN_POSTS: int = max(2, _int(os.getenv("CRISIS_TRACKER_MIN_POSTS"), 3))
CRISIS_TRACKER_WINDOW_HOURS: float = max(
    0.5, _float(os.getenv("CRISIS_TRACKER_WINDOW_HOURS"), 2.0)
)
CRISIS_TRACKER_UNPIN_HOURS: float = max(
    1.0, _float(os.getenv("CRISIS_TRACKER_UNPIN_HOURS"), 12.0)
)

# ═══════════════════════════════════════════════════
# Smart Pacing & Persistent Publish Queue
# ═══════════════════════════════════════════════════
ENABLE_SMART_PACING: bool = _bool(os.getenv("ENABLE_SMART_PACING"), True)
MAX_NORMAL_POSTS_PER_CYCLE: int = max(1, _int(os.getenv("MAX_NORMAL_POSTS_PER_CYCLE"), 3))
INTRA_CYCLE_POST_DELAY_SECONDS: float = max(0.0, _float(os.getenv("INTRA_CYCLE_POST_DELAY_SECONDS"), 25.0))
MIN_MINUTES_BETWEEN_NORMAL_POSTS: float = max(0.0, _float(os.getenv("MIN_MINUTES_BETWEEN_NORMAL_POSTS"), 5.0))
MAX_QUEUED_ARTICLE_AGE_HOURS: int = max(1, _int(os.getenv("MAX_QUEUED_ARTICLE_AGE_HOURS"), 4))
MAX_QUEUE_SIZE: int = max(1, _int(os.getenv("MAX_QUEUE_SIZE"), 12))

# ═══════════════════════════════════════════════════
# Paced 8-Post Batch Engine (Telegram-First + Round-Robin Channel Diversity + 1-Min Cadence)
# ═══════════════════════════════════════════════════
ENABLE_BATCH_PACING_ENGINE: bool = _bool(os.getenv("ENABLE_BATCH_PACING_ENGINE"), True)
BATCH_TARGET_POSTS: int = max(1, _int(os.getenv("BATCH_TARGET_POSTS"), 8))
BATCH_PUBLISH_INTERVAL_SECONDS: float = max(
    0.0, _float(os.getenv("BATCH_PUBLISH_INTERVAL_SECONDS"), 60.0)
)
BATCH_REST_COOLDOWN_MINUTES: float = max(
    0.0, _float(os.getenv("BATCH_REST_COOLDOWN_MINUTES"), 15.0)
)
BATCH_ALIGN_TO_MINUTE_BOUNDARY: bool = _bool(
    os.getenv("BATCH_ALIGN_TO_MINUTE_BOUNDARY"), True
)
BATCH_SOURCE_MIX: dict[str, int] = {
    "telegram": max(0, _int(os.getenv("BATCH_MIX_TELEGRAM"), 8)),
    "search": max(0, _int(os.getenv("BATCH_MIX_SEARCH"), 1)),
}
# Per-cycle per-source/channel cap to prevent a single noisy channel from monopolizing a batch
MAX_POSTS_PER_SOURCE_PER_CYCLE: int = max(1, _int(os.getenv("MAX_POSTS_PER_SOURCE_PER_CYCLE"), 2))
# Target share of published posts coming from Telegram channels (95% Telegram / 5% Search)
TELEGRAM_TARGET_SHARE: float = max(0.0, min(1.0, _float(os.getenv("TELEGRAM_TARGET_SHARE"), 0.95)))
# Maximum rolling-24h share of published posts coming from Search/Web (DDG, GDELT, generic RSS)
SEARCH_MAX_SHARE: float = max(0.0, min(1.0, _float(os.getenv("SEARCH_MAX_SHARE"), 0.05)))
# Maximum Search/Web posts allowed in a single publishing cycle when Telegram has leftover slots
SEARCH_MAX_PER_CYCLE: int = max(0, _int(os.getenv("SEARCH_MAX_PER_CYCLE"), 1))
# Minimum Telegram candidates in a cycle that reduces that cycle's Search/Web cap to 0
TELEGRAM_SUFFICIENT_CYCLE_MIN: int = max(1, _int(os.getenv("TELEGRAM_SUFFICIENT_CYCLE_MIN"), 5))

# ═══════════════════════════════════════════════════
# News Prioritization & Balancer (5-of-8 Bashur Quota + 60/40 Category Ratio)
# ═══════════════════════════════════════════════════
PRIMARY_CATEGORY_RATIO: float = _float(os.getenv("PRIMARY_CATEGORY_RATIO"), 0.60)
SECONDARY_CATEGORY_RATIO: float = _float(os.getenv("SECONDARY_CATEGORY_RATIO"), 0.40)
FALLBACK_WINDOW_MINUTES: int = _int(os.getenv("FALLBACK_WINDOW_MINUTES"), 20)

BATCH_PUBLISH_LIMIT: int = _int(os.getenv("BATCH_PUBLISH_LIMIT"), 8)
BASHUR_QUOTA_PER_8: int = _int(os.getenv("BASHUR_QUOTA_PER_8"), 5)
GLOBAL_QUOTA_PER_8: int = max(0, 8 - BASHUR_QUOTA_PER_8)
BASHUR_TARGET_RATIO: float = BASHUR_QUOTA_PER_8 / 8.0
GLOBAL_TARGET_RATIO: float = 1.0 - BASHUR_TARGET_RATIO

# Strict Topic Mix Quota per 8 posts: min 7 Politics/War + max 1 Economy OR Cybersecurity
POLITICS_WAR_MIN_PER_8: int = _int(os.getenv("POLITICS_WAR_MIN_PER_8"), 7)
ECON_CYBER_MAX_PER_8: int = max(0, 8 - POLITICS_WAR_MIN_PER_8)
ECON_CYBER_MIN_SCORE: float = _float(os.getenv("ECON_CYBER_MIN_SCORE"), 7.5)

# ═══════════════════════════════════════════════════
# Strict Editorial Policy & Geographic Distribution
# ═══════════════════════════════════════════════════
# Restricted active publication categories: Military/War, High-Level Politics, Kurdistan (Bashur only)
ALLOWED_EDITORIAL_CATEGORIES: set[str] = {
    "military_conflict",
    "politics_world",
    "kurdistan",
}

DISABLED_EDITORIAL_CATEGORIES: set[str] = {
    "economy_markets",
    "ai_tech",
    "cybersecurity",
    "science_space",
    "sports",
    "entertainment",
    "culture",
    "lifestyle",
    "health",
    "weather",
    "business",
    "corporate",
    "cryptocurrency",
}

# 90/10 Middle East vs Global geographic distribution
MIDDLE_EAST_TARGET_RATIO: float = _float(os.getenv("MIDDLE_EAST_TARGET_RATIO"), 0.90)
GLOBAL_MAX_RATIO: float = _float(os.getenv("GLOBAL_MAX_RATIO"), 0.10)
# Rolling 24-hour global (non-Middle-East) publishing cap (default 25, configurable via env var)
MAX_GLOBAL_POSTS_PER_DAY: int = max(0, _int(os.getenv("MAX_GLOBAL_POSTS_PER_DAY"), 25))
# At most 1 Global post per batch
MAX_GLOBAL_POSTS_PER_BATCH: int = max(0, min(1, _int(os.getenv("MAX_GLOBAL_POSTS_PER_BATCH"), 1)))
# Renewable Global reservation lease TTL (seconds) and bounded Telegram publish deadline
GLOBAL_RESERVATION_LEASE_SECONDS: int = max(60, min(900, _int(os.getenv("GLOBAL_RESERVATION_LEASE_SECONDS"), 180)))
TELEGRAM_PUBLISH_TIMEOUT_SECONDS: float = max(30.0, min(300.0, _float(os.getenv("TELEGRAM_PUBLISH_TIMEOUT_SECONDS"), 120.0)))

REGION_KURDISTAN_BASHUR: str = "kurdistan_bashur"
REGION_MIDDLE_EAST: str = "middle_east"
REGION_GLOBAL: str = "global"
VALID_GEOGRAPHIC_REGIONS: tuple[str, ...] = (
    REGION_KURDISTAN_BASHUR,
    REGION_MIDDLE_EAST,
    REGION_GLOBAL,
)

# ═══════════════════════════════════════════════════
# Network
# ═══════════════════════════════════════════════════
REQUEST_TIMEOUT: int = _int(os.getenv("REQUEST_TIMEOUT"), 8)
MAX_RETRIES: int = _int(os.getenv("MAX_RETRIES"), 3)
MAX_IMAGE_SIZE_MB: int = _int(os.getenv("MAX_IMAGE_SIZE_MB"), 5)
MAX_IMAGE_SIZE_BYTES: int = MAX_IMAGE_SIZE_MB * 1024 * 1024

# ═══════════════════════════════════════════════════
# User-Agent for HTTP requests
# ═══════════════════════════════════════════════════
USER_AGENT: str = "KurdishGlobalNewsBot/1.0 (news aggregation research)"

# ═══════════════════════════════════════════════════
# Backup
# ═══════════════════════════════════════════════════
BACKUP_DIR: str = str(_PROJECT_ROOT / "backups")
BACKUP_INTERVAL_HOURS: int = _int(os.getenv("BACKUP_INTERVAL_HOURS"), 6)

# ═══════════════════════════════════════════════════
# Canonical News Categories & Metadata
# ═══════════════════════════════════════════════════
CATEGORY_META: dict[str, dict[str, str]] = {
    "kurdistan": {"label": "کوردستان", "emoji": "☀️"},
    "military_conflict": {"label": "شەڕ و سەربازی", "emoji": "⚔️"},
    "politics_world": {"label": "سیاسەت و جیهان", "emoji": "🌍"},
    "economy_markets": {"label": "ئابووری و بازاڕ", "emoji": "📈"},
    "ai_tech": {"label": "تەکنەلۆژیا و زیرەکیی دەستکرد", "emoji": "🤖"},
    "cybersecurity": {"label": "ئاسایشی سایبەری", "emoji": "🛡️"},
    "science_space": {"label": "زانست و بۆشایی ئاسمان", "emoji": "🚀"},
}

CANONICAL_CATEGORIES: tuple[str, ...] = tuple(CATEGORY_META.keys())

NEWS_CATEGORIES: list[str] = list(CANONICAL_CATEGORIES) + [
    "International Politics",
    "World Leaders & Governments",
    "Wars & Armed Conflicts",
    "Military & Defense",
    "Diplomacy & International Relations",
    "Global Economy & Financial Markets",
    "AI & Technology",
    "Science & Research",
    "Health & Medical",
    "Climate & Environment",
    "Natural Disasters & Emergencies",
    "Energy, Oil & Gas",
    "Cybersecurity",
    "International Organizations",
    "Human Rights & Humanitarian",
    "Criminal Investigations & Security",
    "Space & Astronomy",
    "International Sports",
    "Business & Corporate",
    "Other Significant Events",
]

# Primary category focus (~60% target)
PRIMARY_CATEGORIES: set[str] = {
    "kurdistan",
    "military_conflict",
    "politics_world",
    "Wars & Armed Conflicts",
    "Military & Defense",
    "World Leaders & Governments",
    "International Politics",
    "Diplomacy & International Relations",
}

# Secondary category focus (~40% target)
SECONDARY_CATEGORIES: set[str] = {
    cat for cat in NEWS_CATEGORIES if cat not in PRIMARY_CATEGORIES
}


def is_primary_category(category: str | None) -> bool:
    """Return True if category belongs to Primary Focus (Kurdistan, War, Military, World Politics)."""
    if not category:
        return False
    return category in PRIMARY_CATEGORIES


# ═══════════════════════════════════════════════════
# Search Keywords (for DuckDuckGo and other search sources)
# Weighted 60% Primary Focus / 40% Secondary Focus
# ═══════════════════════════════════════════════════
SEARCH_KEYWORDS: list[str] = [
    # ── Primary Focus (~60%): Kurdistan (4 Parts), Wars, Military, Geopolitics ──
    "Kurdistan Erbil Sulaymaniyah Kirkuk",
    "Rojava Qamishli Kobani SDF Syria",
    "Diyarbakir Amed Van Kurdish Turkey",
    "Rojhelat Sanandaj Mahabad Kermanshah Iran",
    "war armed conflict combat",
    "military defense airstrike missile",
    "world leaders president prime minister",
    "UN Security Council resolution",
    "NATO military alliance summit",
    "geopolitical crisis escalation conflict",
    "international sanctions crisis",
    "ceasefire peace negotiations treaty",
    # ── Secondary Focus (~40%): AI, Cyber, Economy, Science ──
    "artificial intelligence AI model breakthrough",
    "cybersecurity major cyberattack ransomware breach",
    "zero-day exploit cyber espionage hacking",
    "global economy inflation financial crisis",
    "stock market semiconductors Nvidia tech earnings",
    "science space mission exploration NASA",
    "global energy oil gas supply crisis",
    "major earthquake natural disaster emergency",
]

# ═══════════════════════════════════════════════════
# RSS Feeds (Prioritized Regional + Global Sources)
# Weighted ~60% Primary Focus / ~40% Secondary Focus
# ═══════════════════════════════════════════════════
DEMOTED_NOISY_WESTERN_SOURCES: set[str] = {
    "the guardian",
    "the guardian world",
    "guardian",
    "dw news",
    "dw",
    "france24",
    "france24 en",
    "cnbc",
    "cnbc world",
    "bleepingcomputer",
}

HIGH_PRIORITY_REGIONAL_SOURCES: set[str] = {
    "al jazeera",
    "al jazeera arabic",
    "al jazeera - breaking",
    "ajanews",
    "الجزيرة",
    "قناة الجزيرة",
    "rudaw",
    "rudaw sorani",
    "rudaw digital",
    "rudaw english",
    "rudawkurdish",
    "kurdistan24",
    "kurdistan24 sorani",
    "kurdistan24 en",
    "kurdistan24tv",
    "k24",
    "nrt",
    "nrt tv",
    "shafaq news",
    "shafaqnews",
    "basnews",
    "englishbasnews",
    "pukmedia",
    "pukmedia sorani",
    "pukmedia en",
    "north press agency",
    "rojava information center",
    "rawafid",
    "rawafiid",
}

BLOCKED_WESTERN_OUTLET_DOMAINS: tuple[str, ...] = (
    "bbc.com",
    "bbc.co.uk",
    "theguardian.com",
    "guardian.co.uk",
    "dw.com",
    "france24.com",
    "apnews.com",
    "cnbc.com",
    "militarytimes.com",
    "defensenews.com",
    "bleepingcomputer.com",
    "nytimes.com",
    "cnn.com",
    "politico.com",
    "politico.eu",
    "euronews.com",
    "npr.org",
    "washingtonpost.com",
    "foxnews.com",
    "nbcnews.com",
    "abcnews.go.com",
    "cbsnews.com",
    "news.sky.com",
    "sky.com",
    "bloomberg.com",
    "wsj.com",
    "forbes.com",
    "telegraph.co.uk",
    "independent.co.uk",
    "spiegel.de",
    "lemonde.fr",
    "thehackernews.com",
    "space.com",
)

BLOCKED_WESTERN_OUTLET_NAMES: tuple[str, ...] = (
    "bbc",
    "the guardian",
    "guardian",
    "dw news",
    "deutsche welle",
    "france24",
    "france 24",
    "ap news",
    "associated press",
    "cnbc",
    "military times",
    "defense news",
    "bleepingcomputer",
    "new york times",
    "nytimes",
    "cnn",
    "politico",
    "euronews",
    "npr",
    "washington post",
    "fox news",
    "nbc news",
    "abc news",
    "cbs news",
    "sky news",
    "bloomberg",
    "wall street journal",
    "forbes",
    "the hacker news",
    "space.com",
)


def is_blocked_western_source(url: str = "", source_name: str = "") -> bool:
    """
    Enforce strict Reuters-only external Western source whitelist:
    returns True for blocked US/European outlets (BBC, DW, France24, The Guardian,
    AP, CNBC, Military Times, BleepingComputer, NYT, CNN, Politico, Euronews, etc.),
    while ALWAYS allowing Reuters and Kurdistan/Iraq/Middle East regional sources.
    """
    from urllib.parse import urlparse

    src = (source_name or "").strip().lower()
    host = ""
    if url:
        try:
            host = (urlparse(url.strip()).hostname or "").lower().removeprefix("www.")
        except Exception:
            host = ""

    if "reuters" in src or host == "reuters.com" or host.endswith(".reuters.com"):
        return False

    if host and any(host == d or host.endswith(f".{d}") for d in BLOCKED_WESTERN_OUTLET_DOMAINS):
        return True

    if src and any(name in src for name in BLOCKED_WESTERN_OUTLET_NAMES):
        return True

    return False


RSS_FEEDS: list[dict[str, object]] = [
    # ── Primary Focus Feeds (~60%): Al Jazeera, Kurdistan, Iraq & Reuters (sole external Western feed) ──
    {"name": "Al Jazeera", "url": "https://www.aljazeera.com/xml/rss/all.xml", "category": "politics_world", "enabled": True},
    {"name": "Rudaw Sorani", "url": "https://www.rudaw.net/sorani/rss", "category": "kurdistan", "enabled": True},
    {"name": "Kurdistan24 Sorani", "url": "https://www.kurdistan24.net/ckb/rss.xml", "category": "kurdistan", "enabled": True},
    {"name": "Shafaq News", "url": "https://shafaq.com/en/rss", "category": "politics_world", "enabled": True},
    {"name": "Reuters World", "url": "https://feeds.reuters.com/Reuters/worldNews", "category": "politics_world", "enabled": False},
    {"name": "BBC World", "url": "https://feeds.bbci.co.uk/news/world/rss.xml", "category": "politics_world", "enabled": False},
    {"name": "AP News", "url": "https://rsshub.app/apnews/topics/apf-topnews", "category": "politics_world", "enabled": False},
    {"name": "NPR News", "url": "https://feeds.npr.org/1001/rss.xml", "category": "politics_world", "enabled": False},
    {"name": "UN News", "url": "https://news.un.org/feed/subscribe/en/news/all/rss.xml", "category": "politics_world", "enabled": False},
    {"name": "Defense News Global", "url": "https://www.defensenews.com/arc/outboundfeeds/rss/category/global/", "category": "military_conflict", "enabled": False},
    {"name": "Military Times", "url": "https://www.militarytimes.com/arc/outboundfeeds/rss/category/news/", "category": "military_conflict", "enabled": False},
    {"name": "GDELT Events", "url": "http://data.gdeltproject.org/gdeltv2/lastupdate.txt", "category": "military_conflict", "enabled": False},

    # ── Secondary Focus Feeds (~40%): Reuters-only external secondary; all US/EU domestic feeds disabled ──
    {"name": "Reuters Technology", "url": "https://feeds.reuters.com/reuters/technologyNews", "category": "ai_tech", "enabled": False},
    {"name": "BBC Technology", "url": "https://feeds.bbci.co.uk/news/technology/rss.xml", "category": "ai_tech", "enabled": False},
    {"name": "The Hacker News", "url": "https://feeds.feedburner.com/TheHackersNews", "category": "cybersecurity", "enabled": False},
    {"name": "BleepingComputer", "url": "https://www.bleepingcomputer.com/feed/", "category": "cybersecurity", "enabled": False},
    {"name": "Reuters Business", "url": "https://feeds.reuters.com/reuters/businessNews", "category": "economy_markets", "enabled": False},
    {"name": "CNBC World", "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362", "category": "economy_markets", "enabled": False},
    {"name": "Reuters Science", "url": "https://feeds.reuters.com/reuters/scienceNews", "category": "science_space", "enabled": False},
    {"name": "Space.com", "url": "https://www.space.com/feeds/all", "category": "science_space", "enabled": False},
]

# ═══════════════════════════════════════════════════
# Public Telegram News & Video Channels (https://t.me/s/{username})
# Extra channels can be appended via TELEGRAM_EXTRA_CHANNELS (comma-separated usernames or JSON list).
# ═══════════════════════════════════════════════════
_DEFAULT_TELEGRAM_SOURCE_CHANNELS: list[dict[str, str]] = [
    # Official International / Middle East Tier-1 Breaking Wire (Arabic — lang="ar", credibility_tier=1)
    {"username": "AjaNews", "url": "https://t.me/s/AjaNews", "name": "Al Jazeera", "region_hint": "middle_east", "lang": "ar", "credibility_tier": "1", "source_group": "aljazeera"},
    # Southern Kurdistan & Iraq Regional Outlets
    {"username": "Kurdistan24news", "url": "https://t.me/s/Kurdistan24news", "name": "Kurdistan24", "region_hint": "kurdistan_bashur", "lang": "ckb", "credibility_tier": "2", "source_group": "kurdistan24"},
    {"username": "nrttvofficial", "url": "https://t.me/s/nrttvofficial", "name": "NRT", "region_hint": "kurdistan_bashur", "lang": "ckb", "credibility_tier": "2", "source_group": "nrt"},
    {"username": "shafaaqnews", "url": "https://t.me/s/shafaaqnews", "name": "Shafaq News", "region_hint": "kurdistan_bashur", "lang": "ar", "credibility_tier": "2", "source_group": "shafaq"},
    {"username": "RudawArabic", "url": "https://t.me/s/RudawArabic", "name": "Rudaw", "region_hint": "kurdistan_bashur", "lang": "ar", "credibility_tier": "2", "source_group": "rudaw"},
    # Middle East & International Breaking News / OSINT Video Channels
    {"username": "IranintlTV", "url": "https://t.me/s/IranintlTV", "name": "Iran International", "region_hint": "middle_east", "lang": "en", "credibility_tier": "2", "source_group": "iranintl"},
    {"username": "MiddleEastEye_TG", "url": "https://t.me/s/MiddleEastEye_TG", "name": "Middle East Eye", "region_hint": "middle_east", "lang": "en", "credibility_tier": "2", "source_group": "middleeasteye"},
    # Video-Rich Public Breaking News & OSINT Channels (direct <video src="..."> MP4 feeds on t.me/s/...)
    {"username": "clashreport", "url": "https://t.me/s/clashreport", "name": "Clash Report", "region_hint": "middle_east", "lang": "en", "credibility_tier": "2", "source_group": "clashreport"},
    {"username": "TRTWorld", "url": "https://t.me/s/TRTWorld", "name": "TRT World", "region_hint": "middle_east", "lang": "en", "credibility_tier": "2", "source_group": "trtworld"},
    {"username": "OSINTdefender", "url": "https://t.me/s/OSINTdefender", "name": "OSINTdefender", "region_hint": "middle_east", "lang": "en", "credibility_tier": "2", "source_group": "osintdefender"},
    {"username": "Middle_East_Spectator", "url": "https://t.me/s/Middle_East_Spectator", "name": "Middle East Spectator", "region_hint": "middle_east", "lang": "en", "credibility_tier": "2", "source_group": "mespectator"},
    {"username": "intelslava", "url": "https://t.me/s/intelslava", "name": "Intel Slava Z", "region_hint": "global", "lang": "en", "credibility_tier": "2", "source_group": "intelslava"},
    {"username": "DDGeopolitics", "url": "https://t.me/s/DDGeopolitics", "name": "DD Geopolitics", "region_hint": "middle_east", "lang": "en", "credibility_tier": "2", "source_group": "ddgeopolitics"},
    {"username": "GeoPWatch", "url": "https://t.me/s/GeoPWatch", "name": "GeoPWatch", "region_hint": "middle_east", "lang": "en", "credibility_tier": "2", "source_group": "geopwatch"},
    {"username": "rnintel", "url": "https://t.me/s/rnintel", "name": "Rerum Novarum Intel", "region_hint": "middle_east", "lang": "en", "credibility_tier": "2", "source_group": "rnintel"},
    {"username": "liveuamap", "url": "https://t.me/s/liveuamap", "name": "Liveuamap", "region_hint": "global", "lang": "en", "credibility_tier": "2", "source_group": "liveuamap"},
    {"username": "BellumActaNews", "url": "https://t.me/s/BellumActaNews", "name": "Bellum Acta", "region_hint": "global", "lang": "en", "credibility_tier": "2", "source_group": "bellumacta"},
    {"username": "disclosetv", "url": "https://t.me/s/disclosetv", "name": "Disclose.tv", "region_hint": "global", "lang": "en", "credibility_tier": "2", "source_group": "disclosetv"},
    # High-Speed Regional Breaking News & Video Channels (strictly neutralized via 2-layer terminology filter)
    {"username": "SabrenNewss", "url": "https://t.me/s/SabrenNewss", "name": "Sabereen News", "region_hint": "middle_east", "lang": "ar", "credibility_tier": "3", "source_group": "sabereen"},
    {"username": "Sabren_News1", "url": "https://t.me/s/Sabren_News1", "name": "Sabereen News Plus", "region_hint": "middle_east", "lang": "ar", "credibility_tier": "3", "source_group": "sabereen"},
]


def _normalize_telegram_channel_url(entry: dict[str, str]) -> str:
    """Return case-normalized canonical `https://t.me/s/<username>` URL for deduplication."""
    raw_url = str(entry.get("url") or "").strip().rstrip("/")
    if raw_url:
        return raw_url.lower()
    uname = str(entry.get("username") or "").strip().lstrip("@")
    return f"https://t.me/s/{uname.lower()}" if uname else ""


def _load_telegram_source_channels() -> list[dict[str, str]]:
    """Build active public Telegram channel roster, deduplicating channel URLs case-insensitively."""
    import json as _json

    channels: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    def _append_unique(item: dict[str, str]) -> None:
        uname = str(item.get("username") or "").strip().lstrip("@")
        if not uname:
            return
        entry = dict(item)
        entry["username"] = uname
        entry.setdefault("url", f"https://t.me/s/{uname}")
        norm_url = _normalize_telegram_channel_url(entry)
        if not norm_url or norm_url in seen_urls:
            return
        seen_urls.add(norm_url)
        channels.append(entry)

    for ch in _DEFAULT_TELEGRAM_SOURCE_CHANNELS:
        _append_unique(ch)

    raw_extra = os.getenv("TELEGRAM_EXTRA_CHANNELS", "").strip()
    if not raw_extra:
        return channels

    if raw_extra.startswith("["):
        try:
            parsed = _json.loads(raw_extra)
            if isinstance(parsed, list):
                for entry in parsed:
                    if isinstance(entry, dict) and entry.get("username"):
                        uname = str(entry["username"]).strip().lstrip("@")
                        _append_unique(
                            {
                                "username": uname,
                                "url": str(entry.get("url") or f"https://t.me/s/{uname}").strip(),
                                "name": str(entry.get("name") or uname).strip(),
                                "region_hint": str(entry.get("region_hint") or "middle_east").strip(),
                                "lang": str(entry.get("lang") or "en").strip(),
                                "credibility_tier": str(entry.get("credibility_tier") or "2").strip(),
                                "source_group": str(entry.get("source_group") or uname.lower()).strip(),
                            }
                        )
                return channels
        except Exception:
            pass

    for token in raw_extra.split(","):
        uname = token.strip().lstrip("@")
        if not uname:
            continue
        _append_unique(
            {
                "username": uname,
                "url": f"https://t.me/s/{uname}",
                "name": uname,
                "region_hint": "middle_east",
                "lang": "en",
                "credibility_tier": "2",
                "source_group": uname.lower(),
            }
        )
    return channels


TELEGRAM_SOURCE_CHANNELS: list[dict[str, str]] = _load_telegram_source_channels()

# Real-time hybrid fast-poll tuning (unjoined monitored channels, zero auto-joining)
_DEFAULT_REALTIME_TIER1_FAST_POLL_CHANNELS: tuple[str, ...] = (
    "SabrenNewss",
    "AjaNews",
    "AlHadath",
    "IranintlTV",
    "Middle_East_Spectator",
    "clashreport",
    "Kurdistan24news",
    "RudawArabic",
    "OSINTdefender",
    "IRNA_1313",
)
_raw_rt_tier1 = os.getenv("REALTIME_TIER1_FAST_POLL_CHANNELS", "").strip()
REALTIME_TIER1_FAST_POLL_CHANNELS: tuple[str, ...] = (
    tuple(s.strip().lstrip("@") for s in _raw_rt_tier1.split(",") if s.strip().lstrip("@"))
    if _raw_rt_tier1
    else _DEFAULT_REALTIME_TIER1_FAST_POLL_CHANNELS
)
REALTIME_TIER1_FAST_POLL_INTERVAL_SECONDS: float = max(
    5.0, min(60.0, _float(os.getenv("REALTIME_TIER1_FAST_POLL_INTERVAL_SECONDS"), 12.0))
)
REALTIME_OTHER_FAST_POLL_INTERVAL_SECONDS: float = max(
    10.0, min(120.0, _float(os.getenv("REALTIME_OTHER_FAST_POLL_INTERVAL_SECONDS"), 25.0))
)
REALTIME_FAST_POLL_CONCURRENCY: int = max(
    1, min(8, _int(os.getenv("REALTIME_FAST_POLL_CONCURRENCY"), 4))
)

# High-speed video sources prioritized ahead of text-only candidates when a post carries a valid `video_url`
_raw_priority_video_sources = os.getenv("PRIORITY_VIDEO_SOURCES", "").strip()
PRIORITY_VIDEO_SOURCES: set[str] = (
    {s.strip() for s in _raw_priority_video_sources.split(",") if s.strip()}
    if _raw_priority_video_sources
    else {"Sabereen News", "Sabereen News Plus"}
)

# ═══════════════════════════════════════════════════
# Source Verification & Dominance Caps
# ═══════════════════════════════════════════════════
ENABLE_SOURCE_VERIFICATION: bool = _bool(os.getenv("ENABLE_SOURCE_VERIFICATION"), True)
ENABLE_SOURCE_DOMINANCE_CAP: bool = _bool(os.getenv("ENABLE_SOURCE_DOMINANCE_CAP"), True)
MAX_POSTS_PER_SOURCE_GROUP_IN_WINDOW: int = _int(os.getenv("MAX_POSTS_PER_SOURCE_GROUP_IN_WINDOW"), 2)

# ═══════════════════════════════════════════════════
# Source Credibility Scores
# ═══════════════════════════════════════════════════
SOURCE_CREDIBILITY: dict[str, float] = {
    # Prioritized Tier-1 Regional & Wire Services
    "al jazeera": 0.92,
    "al jazeera arabic": 0.92,
    "ajanews": 0.92,
    "الجزيرة": 0.92,
    "rudaw": 0.95,
    "rudaw sorani": 0.95,
    "rudaw digital": 0.95,
    "kurdistan24": 0.95,
    "kurdistan24 sorani": 0.95,
    "nrt": 0.92,
    "nrt tv": 0.92,
    "shafaq news": 0.91,
    "basnews": 0.90,
    "centcom": 0.94,
    "reuters": 0.95,
    "associated press": 0.95,
    "ap news": 0.95,
    "bbc": 0.93,
    "bbc news": 0.93,
    "un news": 0.90,
    "who": 0.90,
    "cnn": 0.78,
    "new york times": 0.84,
    "washington post": 0.82,
    "sky news": 0.72,
    "space.com": 0.75,
    "liveuamap": 0.82,
    "clash report": 0.80,
    "clashreport": 0.80,
    "trt world": 0.86,
    "trtworld": 0.86,
    "iran international": 0.84,
    "iranintltv": 0.84,
    "middle east eye": 0.84,
    "middleeasteye_tg": 0.84,
    "bellum acta": 0.78,
    "bellumactanews": 0.78,
    "disclose.tv": 0.76,
    "disclosetv": 0.76,
    "middle east spectator": 0.78,
    "intel slava z": 0.72,
    "intelslava": 0.72,
    "dd geopolitics": 0.75,
    "ddgeopolitics": 0.75,
    "geopwatch": 0.78,
    "rerum novarum intel": 0.78,
    "rnintel": 0.78,
    "rawafid": 0.76,
    "aurora intel": 0.80,
    "osinttechnical": 0.80,
    "faytuks news": 0.80,
    "intel crab": 0.78,
    "osintdefender": 0.78,
    "elint news": 0.80,
    "pukmedia": 0.85,
    "north press agency": 0.84,
    "rojava information center": 0.84,
    "bianet": 0.80,
    "khrn": 0.84,
    "defense news": 0.84,
    "the hacker news": 0.78,
    # Demoted noisy Western / European domestic feeds
    "npr": 0.55,
    "the guardian": 0.45,
    "the guardian world": 0.45,
    "france24": 0.45,
    "dw": 0.45,
    "cnbc": 0.35,
    "bleepingcomputer": 0.35,
    "sabereen news": 0.72,
    "sabereen plus": 0.72,
    "sabereen news plus": 0.72,
    "google news": 0.78,
    "default": 0.50,
}

# ═══════════════════════════════════════════════════
# Category-to-emoji mapping for Telegram posts
# ═══════════════════════════════════════════════════
CATEGORY_EMOJIS: dict[str, str] = {
    # Canonical 7 categories
    "kurdistan": "☀️",
    "military_conflict": "⚔️",
    "politics_world": "🌍",
    "economy_markets": "📈",
    "ai_tech": "🤖",
    "cybersecurity": "🛡️",
    "science_space": "🚀",
    # Legacy fallbacks
    "International Politics": "🌍",
    "World Leaders & Governments": "🌍",
    "Wars & Armed Conflicts": "⚔️",
    "Military & Defense": "⚔️",
    "Diplomacy & International Relations": "🌍",
    "Global Economy & Financial Markets": "📈",
    "AI & Technology": "🤖",
    "Science & Research": "🚀",
    "Health & Medical": "🌍",
    "Climate & Environment": "🌍",
    "Natural Disasters & Emergencies": "🌍",
    "Energy, Oil & Gas": "📈",
    "Cybersecurity": "🛡️",
    "International Organizations": "🌍",
    "Human Rights & Humanitarian": "🌍",
    "Criminal Investigations & Security": "⚔️",
    "Space & Astronomy": "🚀",
    "International Sports": "🌍",
    "Business & Corporate": "📈",
    "Other Significant Events": "🌍",
}

# ═══════════════════════════════════════════════════
# Article statuses
# ═══════════════════════════════════════════════════
class ArticleStatus:
    DISCOVERED = "DISCOVERED"
    VALIDATING = "VALIDATING"
    PROCESSING = "PROCESSING"
    TRANSLATING = "TRANSLATING"
    READY_TO_PUBLISH = "READY_TO_PUBLISH"
    QUEUED = "QUEUED"
    PUBLISHING = "PUBLISHING"
    PUBLISHED = "PUBLISHED"
    FAILED = "FAILED"
    RETRY_PENDING = "RETRY_PENDING"
    REJECTED_DUPLICATE = "REJECTED_DUPLICATE"
    SKIPPED = "SKIPPED"
    EXPIRED = "EXPIRED"


# ═══════════════════════════════════════════════════
# Priority levels
# ═══════════════════════════════════════════════════
class Priority:
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    NORMAL = "NORMAL"
    LOW = "LOW"


# Validate essential config
def validate_config() -> list[str]:
    """Return list of configuration errors (empty = valid)."""
    errors: list[str] = []
    if not TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN == "your_bot_token_here":
        errors.append("TELEGRAM_BOT_TOKEN is not set.")
    if not TELEGRAM_CHANNEL_ID or TELEGRAM_CHANNEL_ID == "@your_channel_id_here":
        errors.append("TELEGRAM_CHANNEL_ID is not set.")
    if NEWS_CHECK_INTERVAL_SECONDS < 10:
        errors.append("NEWS_CHECK_INTERVAL_SECONDS must be >= 10.")
    return errors
