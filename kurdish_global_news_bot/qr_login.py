import asyncio, os, getpass
from dotenv import load_dotenv
import qrcode
from telethon import TelegramClient
from telethon.sessions import StringSession
from telethon.errors import SessionPasswordNeededError

load_dotenv()
api_id = int(os.environ["TG_API_ID"].strip())
api_hash = os.environ["TG_API_HASH"].strip()

async def main():
    client = TelegramClient(StringSession(), api_id, api_hash)
    await client.connect()
    qr = await client.qr_login()
    qrcode.make(qr.url).save("tg_qr.png")
    os.startfile("tg_qr.png")
    print("QR code opened! Scan it in Telegram: Settings -> Devices -> Link Desktop Device")
    try:
        await qr.wait(timeout=120)
    except SessionPasswordNeededError:
        pw = getpass.getpass("Enter your Telegram 2FA password: ")
        await client.sign_in(password=pw)
    print("\n=== COPY THIS TG_SESSION_STRING ===")
    print(client.session.save())
    print("===================================")
    await client.disconnect()

asyncio.run(main())
