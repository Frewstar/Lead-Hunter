"""Shared Telegram Bot API client.

Two layers:
  - send_telegram_message / send_telegram_document: thin wrappers around the
    Bot API HTTP calls. Used for the final run summary in
    scripts/notify_telegram.py, and reused here for interim progress pings.
  - notify_progress: best-effort helper for interim pings from inside the
    pipeline loop (see generator.py). Reads credentials from the
    environment, no-ops if they're missing, and never raises — a Telegram
    hiccup must not crash a lead-generation run.

Module-level code only touches the standard library. scripts/notify_telegram.py
loads this file directly (bypassing src/__init__.py, which pulls in the full
pipeline's dependencies) so the final-summary notification stays a lightweight,
dependency-free script even if the pipeline itself failed to import.
"""

import json
import mimetypes
import os
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def send_telegram_message(token: str, chat_id: str, text: str) -> None:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        resp.read()


def send_telegram_document(token: str, chat_id: str, filepath: Path, caption: str = "") -> None:
    url = f"https://api.telegram.org/bot{token}/sendDocument"
    boundary = uuid.uuid4().hex
    mime_type = mimetypes.guess_type(filepath.name)[0] or "application/octet-stream"

    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="chat_id"\r\n\r\n{chat_id}\r\n'.encode(),
    ]
    if caption:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="caption"\r\n\r\n{caption}\r\n'.encode()
        )
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="document"; filename="{filepath.name}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n".encode()
    )
    parts.append(filepath.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        url,
        data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp.read()


def notify_progress(text: str) -> None:
    """Send an interim progress ping from inside the pipeline loop.

    No-ops silently if TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID aren't set
    (e.g. local runs). Any send failure is logged as a warning rather than
    raised, so a Telegram API hiccup never breaks a lead-generation run.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        return

    from .utils import logger  # lazy: keep module-level imports stdlib-only

    try:
        send_telegram_message(token, chat_id, text)
    except (urllib.error.URLError, OSError) as exc:
        logger.warning(f"Telegram progress ping failed: {exc}")
