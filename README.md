# Kurdish Global News Bot (ڕۆبۆتی هەواڵی جیهانیی کوردی)

### Autonomous 24/7 Real-Time International News & Telegram Publishing Platform

Live Channel: **[@KurdishGlobalNews](https://t.me/KurdishGlobalNews)**

---

## 1. Project Overview & Mission

**Kurdish Global News Bot** is an autonomous, production-grade 24/7 international and Kurdistan news monitoring and Telegram publishing platform built with Python. It monitors breaking developments in real time across Telethon MTProto channels, RSS feeds, Kurdistan regional outlets, and official sources; verifies relevance and credibility; removes cross-source duplicates; translates eligible stories into neutral, broadcast-grade Central Kurdish (Sorani); and publishes them to Telegram.

### Key Operating Principles

- **Real-Time Telethon MTProto Push:** The production runner uses `python main.py --realtime --duration 280` to consume push events from 30+ Telegram channels. Breaking-news delivery is typically about 17 seconds end-to-end across MTProto push, RSS, Kurdistan regional, and official-source coverage.
- **LLM-Only Sorani Translation:** `llm_only=True` requires Gemini or the OpenRouter fallback for translation. Gemini API keys are comma-separated for automatic rotation, with a Sorani glossary, neutrality guard, and strict verification that output is actually Sorani rather than another language.
- **Cross-Source Deduplication:** Supabase (PostgreSQL) provides persistent cross-source history and deduplication. SQLite remains available as a local WAL-backed fallback when the cloud database is unavailable.
- **Branded Circular KGN Media:** Published stories use circular KGN branding overlays on genuine source media. Posts fall back cleanly to a text-only layout when no authentic media is available, and published cards do not add external source links.
- **100% Free Serverless 24/7 Operation:** GitHub Actions runs production cycles through `.github/workflows/news_bot.yml`, externally triggered by `cron-job.org` `workflow_dispatch` calls, while `.github/workflows/weekly_report.yml` sends the weekly analytics report. Supabase stores persistent state and Vercel hosts the admin webhook.

---

## 2. Global News Coverage (20 Categories)

The platform actively aggregates news across 20 global news domains:

1. **International Politics** (سیاسەتی نێودەوڵەتی)
2. **World Leaders & Governments** (سەرکردە و حکومەتەکانی جیهان)
3. **Wars & Armed Conflicts** (شەڕ و ململانێ چەکدارییەکان)
4. **Military & Defense** (پەرەسەندنی سەربازی و بەرگری)
5. **Diplomacy & International Relations** (دیپلۆماسی و پەیوەندییە نێودەوڵەتییەکان)
6. **Global Economy & Financial Markets** (ئابووری جیهانی و بازاڕە دارایییەکان)
7. **AI & Technology** (زیرەکی دەستکرد و تەکنەلۆژیا)
8. **Science & Research** (زانست و توێژینەوە)
9. **Health & Medical** (تەندروستی و پەرەسەندنی پزیشکی)
10. **Climate & Environment** (کەشوهەوا و ژینگە)
11. **Natural Disasters & Emergencies** (کارەساتی سروشتی و فریاگوزاری)
12. **Energy, Oil & Gas** (وزە، نەوت و گاز)
13. **Cybersecurity & Digital Incidents** (ئاسایشی سایبەری و ڕووداوە دیجیتاڵییەکان)
14. **International Organizations** (ڕێکخراوە نێودەوڵەتییەکان - UN, NATO, WHO, IAEA)
15. **Human Rights & Humanitarian** (مافی مرۆڤ و ڕووداوە مرۆیییەکان)
16. **Criminal Investigations & Security** (لێکۆڵینەوەی تاوان و ئاسایشی نێودەوڵەتی)
17. **Space & Astronomy** (بۆشایی ئاسمان و گەردوونناسی)
18. **International Sports** (وەرزشی نێودەوڵەتی)
19. **Business & Corporate** (بازرگانی و کۆمپانیا گەورەکان)
20. **Other Significant Global Events** (ڕووداوە گرنگەکانی تر)

---

## 3. Architecture & Data Flow

```text
[ Telethon MTProto Push (30+ Channels) ]  [ Kurdistan Regional ]  [ RSS/Atom ]  [ Official Sources ]
                   │                                │                   │                 │
                   └────────────────────────────────┴─────────┬─────────┴─────────────────┘
                                                              ▼
                                             [ Real-Time Event Queue ]
                                                              │
                                                              ▼
                                     [ Relevance, Freshness & Editorial Guards ]
                                                              │
                                                              ▼
                         [ Cross-Source Deduplication: Supabase + SQLite WAL ]
                                        ├── Exact URL & Content Matching
                                        ├── RapidFuzz Title Similarity
                                        └── Cross-Source Event Fingerprinting
                                                              │
                                                              ▼
                               [ Gemini / OpenRouter LLM-Only Translation ]
                                        ├── Comma-Separated Gemini Key Rotation
                                        ├── OpenRouter Fallback
                                        ├── Sorani Glossary & Neutrality Guard
                                        └── Strict Non-Sorani Output Verification
                                                              │
                                                              ▼
                                     [ Branded Media & Telegram Publisher ]
                                        ├── Circular KGN Overlay on Real Media
                                        ├── Clean Text-Only Fallback
                                        └── No External Source Links
                                                              │
                                                              ▼
                               [ Supabase Delivery State + SQLite WAL Fallback ]
```

## 4. Tech Stack & Requirements

- **Language:** Python 3.11+
- **Ingestion:** Telethon MTProto, RSS/Atom, aiohttp, feedparser, and BeautifulSoup
- **Translation:** Gemini with comma-separated multi-key rotation and OpenRouter fallback
- **Deduplication:** Supabase (PostgreSQL), RapidFuzz, SQLite WAL
- **Media:** Pillow, Arabic reshaping/BiDi support, and FFmpeg-backed video handling
- **Deployment:** GitHub Actions, cron-job.org, Supabase, and Vercel

## 5. Quick Start (Local Development)

### Step 1: Clone the Repository

```bash
git clone https://github.com/saladinn-dev/kurdish-global-news.git
cd kurdish-global-news
python -m venv .venv
```

### Step 2: Activate the Environment and Install Dependencies

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r kurdish_global_news_bot/requirements.txt
```

### Step 3: Configure Environment Variables

Copy `kurdish_global_news_bot/.env.example` to `.env` and replace placeholders with your own credentials:

```dotenv
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHANNEL_ID=@KurdishGlobalNews
GEMINI_API_KEY=key1,key2,key3
OPENROUTER_API_KEY=your_openrouter_key
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your_supabase_key
TG_API_ID=your_api_id
TG_API_HASH=your_api_hash
TG_SESSION_STRING=your_string_session
```

### Step 4: Run Tests and Launch

```bash
python -m pytest -q
cd kurdish_global_news_bot
python main.py --realtime --duration 280
```

## 6. Cloud 24/7 Deployment

- Add GitHub Actions secrets for `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHANNEL_ID`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`, `TG_API_ID`, `TG_API_HASH`, `TG_SESSION_STRING`, and any optional admin or webhook credentials.
- `.github/workflows/news_bot.yml` runs on a five-minute schedule and can be triggered on demand by `cron-job.org` through a `workflow_dispatch` POST to:

  ```text
  https://api.github.com/repos/saladinn-dev/kurdish-global-news/actions/workflows/news_bot.yml/dispatches
  ```

  Use the safe request body `{"ref":"main"}`. Production cycles run a 280-second bounded real-time window, handing off to the next cycle.
- `.github/workflows/weekly_report.yml` generates and publishes the weekly analytics report.
- Supabase is the primary PostgreSQL cloud backend. SQLite WAL is the fallback local cache used when Supabase is unavailable.
- Vercel serves the admin webhook used for repository administration and operational control.

## 7. Quality Assurance & Editorial Standards

- The pytest suite covers ingestion, real-time handling, deduplication, neutrality, Sorani terminology, media overlays, and fallback resilience.
- Translation is LLM-only: it does not rely on Google Translate or `deep-translator`.
- The neutrality guard rejects partisan framing and off-topic or unverifiable content before publication.
- Strict output verification prevents non-Sorani or untranslated results from being published.
- Media cards use real, attached source media with a circular KGN overlay. If no authentic media is available, the publisher uses a clean text-only fallback.
- Published posts do not include external source links.
