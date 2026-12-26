# Kurdish Global News Bot (ڕۆبۆتی هەواڵی جیهانیی کوردی)
### Autonomous 24/7 Real-Time International News & Telegram Publishing Platform

Live Channel: **[@KurdishGlobalNews](https://t.me/KurdishGlobalNews)**

---

## 1. Project Overview & Mission

**Kurdish Global News Bot** is an autonomous, production-grade 24/7 international and Kurdistan news monitoring and Telegram publishing platform built with Python. It monitors breaking developments in real time across Telegram MTProto channels, international RSS feeds, Kurdistan regional outlets, and official sources, evaluates relevance and credibility, eliminates cross-source duplicates, translates into neutral, broadcast-grade **Central Kurdish (Sorani)** using LLMs, and publishes eligible stories within seconds to Telegram.

### Key Operating Principles
- **Real-Time Push Ingestion:** Connects directly via **Telethon MTProto** (`--realtime`) to 30+ monitored news channels for instant push events, delivering breaking stories in **under 20 seconds** end-to-end, while running RSS and regional catch-up asynchronously in the background.
- **LLM-Only Sorani Translation:** Enforces `llm_only=True` powered by **Gemini** and **OpenRouter** with multi-key rotation, custom Kurdish terminology glossaries, neutral journalistic rewriting, and strict non-Sorani output verification.
- **Cross-Source Deduplication & Editorial Guards:** Combines exact URL matching, fuzzy title similarity, event fingerprinting, and 72-hour **Supabase (PostgreSQL)** history to block duplicates, archives, partisan epithets, and off-topic posts.
- **100% Free Serverless 24/7 Architecture:** Runs continuously via **GitHub Actions** (triggered by `cron-job.org` `workflow_dispatch`), **Supabase** for persistent cloud storage, and **Vercel** for the admin webhook—with full local Windows/Linux support.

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
                                     [ Real-Time Event Queue & Async Catch-Up ]
                                                              │
                                                              ▼
                                    [ Local Pre-Filter & Freshness Validation ]
                                                              │
                                                              ▼
                                      [ Multi-Layer Deduplication (Supabase) ]
                                        ├── In-Memory 24h & 72h History Cache
                                        ├── Exact Canonical URL & Content Hash
                                        ├── RapidFuzz Title Similarity
                                        └── Cross-Source Event Key Matching
                                                              │
                                                              ▼
                                   [ Single-Pass LLM Evaluation & Translation ]
                                        ├── Gemini API (Multi-Key Rotation)
                                        ├── OpenRouter Free Models Fallback
                                        ├── Sorani Glossary & Neutrality Guard
                                        └── Strict Sorani Output Verification
                                                              │
                                                              ▼
                                     [ Branded Media & Telegram Publisher ]
                                        ├── Circular KGN Logo & News Card Overlay
                                        ├── Lazy Video / Album Fetch & FFmpeg Compression
                                        ├── Clean Kurdish RTL HTML Formatting
                                        └── Delivery Confirmation -> Supabase
                                        4. Tech Stack & Requirements
Language: Python 3.11+

Ingestion: Telethon (MTProto real-time push), aiohttp, feedparser, BeautifulSoup4

AI & NLP: Google Gemini API & OpenRouter (llm_only=True), rapidfuzz

Media: Pillow, arabic-reshaper, python-bidi, imageio-ffmpeg

Storage: Supabase (PostgreSQL / PostgREST) primary cloud backend + SQLite WAL local fallback

Deployment: GitHub Actions (.github/workflows/news_bot.yml), cron-job.org (workflow_dispatch), and Vercel (admin webhook)

5. Quick Start (Local Development)
Step 1: Clone the Repository
Bash
git clone [https://github.com/saladinn-dev/kurdish-global-news.git](https://github.com/saladinn-dev/kurdish-global-news.git)
cd kurdish-global-news/kurdish_global_news_bot
Step 2: Create Virtual Environment & Install Dependencies
PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Step 3: Configure Environment Variables
Copy .env.example to .env and fill in your credentials:

Code snippet
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHANNEL_ID=@KurdishGlobalNews
GEMINI_API_KEY=key1,key2,key3,key4
OPENROUTER_API_KEY=your_openrouter_key
SUPABASE_URL=[https://your-project.supabase.co](https://your-project.supabase.co)
SUPABASE_KEY=your_supabase_key
TELETHON_API_ID=your_api_id
TELETHON_API_HASH=your_api_hash
TELETHON_SESSION=your_string_session
Step 4: Run Tests & Launch
PowerShell
python -m pytest -q
python main.py --realtime --duration 280
6. Cloud 24/7 Deployment (GitHub Actions + Supabase + Vercel)
GitHub Secrets: Add TELEGRAM_BOT_TOKEN, TELEGRAM_CHANNEL_ID, GEMINI_API_KEY (supports comma-separated multi-key rotation), OPENROUTER_API_KEY, SUPABASE_URL, SUPABASE_KEY, TELETHON_API_ID, TELETHON_API_HASH, and TELETHON_SESSION under Settings → Secrets and variables → Actions.

Real-Time Scheduling: Configure a free cron-job.org POST trigger every 5 minutes to:

Plaintext
[https://api.github.com/repos/saladinn-dev/kurdish-global-news/actions/workflows/news_bot.yml/dispatches](https://api.github.com/repos/saladinn-dev/kurdish-global-news/actions/workflows/news_bot.yml/dispatches)
with {"ref":"main"} so each 280-second bounded real-time window hands off seamlessly to the next.

Weekly Analytics: .github/workflows/weekly_report.yml automatically generates and sends channel performance summaries.

7. Quality Assurance & Editorial Standards
Automated Test Suite: Comprehensive pytest suite covering real-time ingestion, deduplication, neutrality rules, Sorani terminology, media overlays, and quota/fallback resilience.

Neutral Broadcast Journalism: Strips partisan labels and source watermarks, enforces consistent Kurdistan/regional naming, and blocks raw untranslated or unverified content before publication.

Clean Media Policy: Uses verified real photos, videos, and albums from primary sources—falling back cleanly to text-only posts when no authentic media is attached.
