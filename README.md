# kurdish-global-news

Automated Central Kurdish (Sorani) international and regional news aggregation, translation, media branding, and Telegram publishing platform powering **[@KurdishGlobalNews](https://t.me/KurdishGlobalNews)**.

Runs continuously or in scheduled single-cycle (`--once`) mode on GitHub Actions with persistent Supabase storage and a serverless Vercel Telegram Admin Control Center.

## What it does

- Aggregates breaking and international news from RSS feeds, Kurdistan regional sources, public Telegram channels, official sources, GDELT, DuckDuckGo, and X (Twitter).
- Filters duplicates across Arabic, English, and Sorani Kurdish using multi-layer deduplication (URL hash, RapidFuzz, and cross-language canonical event keys).
- Translates and refines articles into journalistic Sorani Kurdish using Gemini Flash with a custom Sorani glossary, post-translation validation, SQLite/Supabase caching, and automatic fallbacks.
- Generates branded 16:9 news cards (Pillow + `Vazirmatn.ttf` + country flags) and processes videos via FFmpeg (`SAR 1:1`, `yuv420p`, overlays).
- Supports multi-source Breaking News promotion (`🔴 بەپەلە`), in-place live Telegram post updates, corroboration badges, and nightly news digests.
- Includes an authenticated Telegram Admin Control Center (`/status`, `/pause`, `/resume`, `/glossary`, and manual post publishing).

## Project layout

| Path | Role |
| :--- | :--- |
| `kurdish_global_news_bot/main.py` | Entry point (`--once`, continuous loop, `--daily-digest`). |
| `kurdish_global_news_bot/config.py` | Centralized environment and feature configuration. |
| `kurdish_global_news_bot/core/` | Discovery engine, article pipeline, relevance ranker, balancer, and crash recovery. |
| `kurdish_global_news_bot/sources/` | Adapters for RSS, Kurdistan feeds, public Telegram channels, X videos, GDELT, and DuckDuckGo. |
| `kurdish_global_news_bot/processing/` | Tiered Sorani LLM translator, glossary, cross-language deduplicator, card generator, FFmpeg video processor, and live event updater. |
| `kurdish_global_news_bot/storage/` | Parity-tested SQLite and Supabase (PostgreSQL) adapters, SQL migrations, and translation cache. |
| `kurdish_global_news_bot/tg_bot/` | Telegram publisher, manual admin poster, and interactive Admin Control Center. |
| `kurdish_global_news_bot/api/webhook.py` | Serverless Vercel webhook handler for Telegram admin commands and callbacks. |
| `kurdish_global_news_bot/monitoring/` | Watchdog alerts, daily health reports, metrics, and secret redaction. |
| `kurdish_global_news_bot/tests/` | Automated `pytest` test suite (850+ unit and regression tests). |

## Running locally

```bash
cd kurdish_global_news_bot
pip install -r requirements.txt
cp .env.example .env
python main.py --once
