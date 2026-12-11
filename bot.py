#!/usr/bin/env python3
"""Telegram front-end for the clipper: a bot you send an episode to.

Telethon over MTProto, not the plain Bot API: the Bot API refuses to download
files over 20 MB (core.telegram.org/bots/api/methods/getfile), and an episode
is 150-200 MB. MTProto has no such cap, so the bot can pull the whole file and
send the finished clips back (bots may upload up to 50 MB).

Render's free tier only offers web services, so a tiny HTTP listener keeps the
port open while the bot runs in the same process. One job at a time, always:
two ffmpeg runs at once would blow the 512 MB budget.
"""
import asyncio
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from telethon import TelegramClient, events
from telethon.sessions import MemorySession

BASE = Path(__file__).resolve().parent
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
API_ID = int(os.environ.get("TG_API_ID", "0") or 0)
API_HASH = os.environ.get("TG_API_HASH", "").strip()
WORK = Path(os.environ.get("WORK_DIR", "/tmp/jobs"))
MAX_MB = int(os.environ.get("MAX_UPLOAD_MB", "2000"))
CLIPS = os.environ.get("CLIPS", "3")
TARGET_LEN = os.environ.get("TARGET_LEN", "16")
HOOK = os.environ.get("HOOK", "").strip()
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT_S", "5400"))

WORK.mkdir(parents=True, exist_ok=True)
JOBS = {}
JOB_LOCK = asyncio.Lock()


STATE = {"connected": False, "username": None, "error": None}


class Health(BaseHTTPRequestHandler):
    """Render only offers web services on the free plan, so this keeps the port
    open for Render and gives the external pinger something honest to read: 200
    only while the bot is actually connected to Telegram, 503 when it is not."""

    def do_GET(self):  # noqa: N802
        if self.path not in ("/", "/healthz"):
            body, code = b"not found", 404
        elif STATE["connected"]:
            body, code = f"ok bot=@{STATE['username']}".encode(), 200
        else:
            why = STATE["error"] or "starting"
            body = f"not connected: {why}".encode()
            code = 503
        self.send_response(code)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):  # keep the log for the bot only
        pass


def serve():
    port = int(os.environ.get("PORT", "10000"))
    HTTPServer(("0.0.0.0", port), Health).serve_forever()


client = None  # built in main(), after the secrets are checked


def human(n):
    return f"{n / 1048576:.0f} MB" if n >= 1048576 else f"{n / 1024:.0f} KB"


async def cmd_start(event):
    await event.reply(
        "ابعتلي الحلقة (فيديو أو ملف mp4) وأنا أطلّعلك كليبس.\n"
        "الملف الكبير عادي، بستقبله كله.\n"
        "الواحد ورا التاني: لو فيه حد شغال، هقولك تستنى."
    )


async def on_media(event):
    if not event.is_private:
        return
    msg = event.message
    if not (msg.video or msg.document or msg.video_note):
        return
    size = msg.file.size if msg.file else 0
    if size > MAX_MB * 1048576:
        await event.reply(f"الملف كبير أوي ({human(size)}). الحد عندي {MAX_MB} ميجا.")
        return

    if JOB_LOCK.locked():
        await event.reply("فيه شغل شغال دلوقتي، هبدأ فيديو بعد ما يخلص. ابعت الملف تاني بعد شوية.")
        return

    job_id = uuid.uuid4().hex[:8]
    work = WORK / job_id
    work.mkdir(parents=True, exist_ok=True)
    status = await event.reply("استلمت الملف، بنزّله...")
    src = None
    try:
        last = [0.0]

        async def progress(received, total):
            now = time.time()
            if total and now - last[0] > 6:
                last[0] = now
                pct = received * 100 / total
                try:
                    await status.edit(f"بنزّل الملف... {pct:.0f}% ({human(received)} من {human(total)})")
                except Exception:  # noqa: BLE001
                    pass

        src = Path(await msg.download_media(file=str(work), progress_callback=progress))
        await status.edit(f"الملف وصل ({human(src.stat().st_size)}). بقصّ الكليبس...")
        async with JOB_LOCK:
            out_dir = work / "out"
            cmd = [sys.executable, str(BASE / "clipper.py"), str(src),
                   "--out", str(out_dir), "--clips", CLIPS, "--target-len", TARGET_LEN]
            if HOOK:
                cmd += ["--hook", HOOK]
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            lines, sent = [], 0.0
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").rstrip()
                lines.append(text)
                print(text, flush=True)
                if time.time() - sent > 8 and text.startswith("[i]"):
                    sent = time.time()
                    try:
                        await status.edit("شغال...\n" + "\n".join(lines[-4:]))
                    except Exception:  # noqa: BLE001
                        pass
            await asyncio.wait_for(proc.wait(), timeout=JOB_TIMEOUT)
            files = sorted(out_dir.glob("*.mp4")) if out_dir.exists() else []
            files = [f for f in files if f.stat().st_size > 0]
            if not files:
                await status.edit("مقدرتش أطلّع كليب من الملف ده.\n" + "\n".join(lines[-6:]))
                return
            await status.edit(f"خلصت، ببعتلك {len(files)} كليب...")
            for f in files:
                await client.send_file(event.chat_id, str(f), caption=f.name,
                                       supports_streaming=True)
            await status.delete()
    except Exception as e:  # noqa: BLE001
        print("job failed:", e, flush=True)
        try:
            await status.edit(f"حصلت مشكلة: {e}")
        except Exception:  # noqa: BLE001
            pass
    finally:
        shutil.rmtree(work, ignore_errors=True)


async def main():
    global client
    if not TOKEN or not API_ID or not API_HASH:
        raise SystemExit("need TELEGRAM_BOT_TOKEN, TG_API_ID and TG_API_HASH")
    if not (BASE / "clipper.py").exists():
        raise SystemExit("clipper.py is missing next to bot.py")
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is not on PATH")
    threading.Thread(target=serve, daemon=True).start()
    client = TelegramClient(MemorySession(), API_ID, API_HASH)
    client.add_event_handler(cmd_start, events.NewMessage(pattern=r"^/(start|help)\b"))
    client.add_event_handler(on_media, events.NewMessage(incoming=True))
    try:
        await client.start(bot_token=TOKEN)
        me = await client.get_me()
    except Exception as e:  # noqa: BLE001
        STATE["error"] = f"{type(e).__name__}: {e}"
        print("[!] cannot connect:", STATE["error"], flush=True)
        raise
    STATE["connected"] = True
    STATE["username"] = me.username
    print(f"[i] bot up as @{me.username}", flush=True)
    try:
        await client.run_until_disconnected()
    finally:
        STATE["connected"] = False


if __name__ == "__main__":
    asyncio.run(main())
