"""
Kurdish Global News Bot — Main Entry Point

Autonomous 24/7 international news monitoring and Telegram publishing platform.
Discovers news every 60 seconds and publishes eligible stories IMMEDIATELY.
Runs an embedded lightweight async health-check web server for Render / cloud deployment.

Usage:
    python main.py                    # Continuous monitoring loop + health-check web server
    python main.py --once             # Execute a single discovery & publishing cycle, then exit cleanly
    python main.py --daily-digest     # Generate and publish tonight's 24h Kurdish digest, then exit
    python main.py --morning-briefing # Generate and publish the 8:30 AM Erbil morning briefing + markets
    python main.py --weekly-report    # Fetch 7d Telethon analytics and DM Sorani report to ADMIN_CHAT_ID
    python main.py --realtime         # Listen to Telethon NewMessage events in real time (forever)
    python main.py --realtime --duration 270 # Bounded real-time push run (for 5-min GitHub Actions cron)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

from aiohttp import web
from config import validate_config

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Kurdish Global News Bot")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Execute a single discovery and publishing cycle, then exit cleanly.",
    )
    parser.add_argument(
        "--daily-digest",
        action="store_true",
        help="Generate and publish the nightly 24h Kurdish news digest, then exit cleanly.",
    )
    parser.add_argument(
        "--morning-briefing",
        action="store_true",
        help="Generate and publish the 8:30 AM Erbil morning briefing + market snapshot, then exit cleanly.",
    )
    parser.add_argument(
        "--weekly-report",
        action="store_true",
        help="Fetch 7-day Telethon channel analytics and DM a Sorani report to ADMIN_CHAT_ID.",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Listen to Telethon NewMessage events in real time (10-20s breaking latency).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional bounded runtime in seconds for --realtime (0 = run forever).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force publishing the nightly digest or morning briefing even if already sent today.",
    )
    return parser.parse_args(args)


async def handle_health_check(request: web.Request) -> web.Response:
    """Return 200 OK JSON for Render / uptime monitoring keep-alive."""
    return web.json_response({
        "status": "ok",
        "service": "kurdish-global-news",
    })


def create_health_app() -> web.Application:
    """Create lightweight aiohttp web application for health checks."""
    app = web.Application()
    app.router.add_get("/", handle_health_check)
    app.router.add_get("/health", handle_health_check)
    return app


async def run_bot_with_web_server() -> None:
    """Run news engine alongside embedded health check web server."""
    logger = logging.getLogger("main")
    port = int(os.getenv("PORT", "10000"))

    app = create_health_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    logger.info("Embedded health server started on http://0.0.0.0:%d (/ and /health)", port)

    from core.engine import NewsEngine
    engine = NewsEngine()

    try:
        await engine.run_forever()
    finally:
        logger.info("Shutting down embedded health server...")
        await runner.cleanup()


async def run_single_cycle() -> None:
    """Run a single news discovery & publishing cycle.

    Hard internal deadline (default 220s, env CYCLE_DEADLINE_SECONDS): the
    GitHub Actions job times out at 4 minutes (240s) and a cancelled job does not
    save the SQLite cache, so the same backlog reprocesses forever and no
    posts publish. Exiting cleanly before the job timeout lets the cache
    save and the next run make progress.
    """
    import os
    from core.engine import NewsEngine
    engine = NewsEngine()
    deadline = float(os.getenv("CYCLE_DEADLINE_SECONDS", "220"))
    try:
        await asyncio.wait_for(engine.run_once(), timeout=deadline)
    except asyncio.TimeoutError:
        logging.getLogger("main").warning(
            "Cycle deadline %.0fs reached; exiting cleanly so state/cache saves.",
            deadline,
        )


async def run_daily_digest(force: bool = False) -> None:
    """Generate and publish the nightly Kurdish news digest."""
    from core.engine import NewsEngine
    engine = NewsEngine()
    await engine.run_daily_digest(force=force)


async def run_morning_briefing(force: bool = False) -> None:
    """Generate and publish the 8:30 AM Erbil morning briefing + market snapshot."""
    from core.engine import NewsEngine
    engine = NewsEngine()
    await engine.run_morning_briefing(force=force)


async def run_weekly_report(days: int = 7) -> bool:
    """Fetch 7-day Telethon analytics joined with DB metadata and DM ADMIN_CHAT_ID."""
    from monitoring.weekly_report import send_weekly_report
    from storage import create_database
    from storage.migrations import run_migrations

    db = create_database()
    await db.connect()
    if getattr(db, "conn", None) is not None:
        await run_migrations(db.conn)
    try:
        return await send_weekly_report(db, days=days)
    finally:
        await db.close()


async def run_realtime(duration: float = 0.0) -> int:
    """Run Telethon real-time push listener (bounded when duration > 0)."""
    from core.realtime_listener import RealtimeListener

    listener = RealtimeListener()
    return await listener.run(duration=duration)


def main(argv: list[str] | None = None) -> int:
    """Application entry point."""
    args = parse_args(argv)

    from monitoring.logger import setup_logging
    logger = setup_logging()

    if args.realtime:
        dur_label = f"{args.duration:.0f}s" if args.duration and args.duration > 0 else "forever"
        mode_label = f"Real-Time Push Mode (--realtime, duration={dur_label})"
    elif args.weekly_report:
        mode_label = "Weekly Analytics Report Mode (--weekly-report)"
    elif args.morning_briefing:
        mode_label = "Morning Briefing Mode (--morning-briefing)"
    elif args.daily_digest:
        mode_label = "Nightly Digest Mode (--daily-digest)"
    elif args.once:
        mode_label = "Single-Run Mode (--once)"
    else:
        mode_label = "Continuous Mode"

    logger.info("=" * 60)
    logger.info("  Kurdish Global News Bot — Starting [%s]", mode_label)
    logger.info("  Autonomous International News Platform")
    logger.info("=" * 60)

    errors = validate_config()
    if errors:
        for error in errors:
            logger.error("Configuration error: %s", error)
        logger.error(
            "Please configure your .env file. See .env.example for details."
        )
        sys.exit(1)

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    try:
        if args.realtime:
            logger.info("Running Telethon real-time push mode (duration=%.1fs)...", float(args.duration or 0.0))
            exit_code = asyncio.run(run_realtime(duration=float(args.duration or 0.0)))
            logger.info("Real-time run finished cleanly. Exiting with code %d.", exit_code)
            return exit_code
        if args.weekly_report:
            logger.info("Running weekly Telethon analytics report...")
            asyncio.run(run_weekly_report(days=7))
            logger.info("Weekly report run finished cleanly. Exiting with code 0.")
            return 0
        if args.morning_briefing:
            logger.info("Running morning briefing mode (force=%s)...", args.force)
            asyncio.run(run_morning_briefing(force=args.force))
            logger.info("Morning briefing run finished cleanly. Exiting with code 0.")
            return 0
        if args.daily_digest:
            logger.info("Running nightly digest mode (force=%s)...", args.force)
            asyncio.run(run_daily_digest(force=args.force))
            logger.info("Nightly digest run finished cleanly. Exiting with code 0.")
            return 0
        if args.once:
            logger.info("Running single discovery and publishing cycle...")
            asyncio.run(run_single_cycle())
            logger.info("Single cycle completed successfully. Exiting with code 0.")
            return 0
        asyncio.run(run_bot_with_web_server())
        return 0
    except KeyboardInterrupt:
        logger.info("Shutdown requested by user.")
        return 0
    except Exception as e:
        logger.critical("Fatal error: %s", str(e), exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
