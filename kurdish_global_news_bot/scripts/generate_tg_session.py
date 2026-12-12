#!/usr/bin/env python3
"""
Kurdish Global News Bot — One-Time Telethon StringSession Generator

Run locally once to generate `TG_SESSION_STRING` for read-only MTProto channel
fetching and lazy video downloads. Paste the printed string into your local `.env`
or GitHub Actions Secrets (`TG_API_ID`, `TG_API_HASH`, `TG_SESSION_STRING`).

Usage:
    python scripts/generate_tg_session.py
"""

from __future__ import annotations

import asyncio
import getpass
import os
import sys


async def _generate_session_async() -> str:
    try:
        from telethon import TelegramClient
        from telethon.errors import SessionPasswordNeededError
        from telethon.sessions import StringSession
    except ImportError:
        print(
            "Error: 'telethon' is not installed. Install it first with:\n"
            "    pip install telethon",
            file=sys.stderr,
        )
        raise SystemExit(1)

    print("=== Kurdish Global News Bot — Telethon StringSession Generator ===")
    print("Obtain TG_API_ID and TG_API_HASH from https://my.telegram.org/apps\n")

    default_api_id = os.getenv("TG_API_ID", "").strip()
    raw_api_id = input(
        f"Enter TG_API_ID{f' [{default_api_id}]' if default_api_id else ''}: "
    ).strip() or default_api_id
    if not raw_api_id.isdigit() or int(raw_api_id) <= 0:
        print("Error: TG_API_ID must be a positive integer.", file=sys.stderr)
        raise SystemExit(1)
    api_id = int(raw_api_id)

    default_api_hash = os.getenv("TG_API_HASH", "").strip()
    raw_api_hash = input(
        f"Enter TG_API_HASH{' [from env]' if default_api_hash else ''}: "
    ).strip() or default_api_hash
    if not raw_api_hash:
        print("Error: TG_API_HASH cannot be empty.", file=sys.stderr)
        raise SystemExit(1)

    phone = input("Enter phone number (international format, e.g. +9647501234567): ").strip()
    if not phone:
        print("Error: Phone number cannot be empty.", file=sys.stderr)
        raise SystemExit(1)

    client = TelegramClient(StringSession(), api_id, raw_api_hash)
    await client.connect()
    try:
        if not await client.is_user_authorized():
            await client.send_code_request(phone)
            code = input("Enter the Telegram login code you received: ").strip()
            try:
                await client.sign_in(phone=phone, code=code)
            except SessionPasswordNeededError:
                password = getpass.getpass("Two-step verification (2FA) password: ")
                await client.sign_in(password=password)

        session_str = client.session.save()
        if not session_str:
            print("Error: Failed to export StringSession.", file=sys.stderr)
            raise SystemExit(1)
        return session_str
    finally:
        await client.disconnect()


def main() -> None:
    session_string = asyncio.run(_generate_session_async())
    print("\n" + "=" * 72)
    print("SUCCESS! Copy the TG_SESSION_STRING below into GitHub Secrets / .env:")
    print("=" * 72)
    print(session_string)
    print("=" * 72)
    print("\nKeep this string secret — treat it like a password.")


if __name__ == "__main__":
    main()
