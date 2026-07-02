"""Send a Telegram notification summarizing a Lead Hunter workflow run.

Reads the JSON/CSV output produced by the pipeline step, builds a short
plain-text summary (total leads + top 3 by score), and posts it to a
Telegram chat via the Bot API. Also attaches the CSV if one was produced.

Runs even when the pipeline step failed or produced zero leads, so a
Telegram message always goes out instead of leaving the run's outcome
unknown. Uses only the standard library (urllib) — no extra dependencies.
"""

import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Optional


def latest_file(output_dir: Path, pattern: str) -> Optional[Path]:
    matches = sorted(output_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
    return matches[-1] if matches else None


def build_summary(data: dict, header: str) -> str:
    leads = data.get("leads", [])
    lines = [header, f"Total leads: {len(leads)}"]

    if leads:
        top = sorted(
            leads,
            key=lambda lead: lead.get("score", {}).get("overall_score", 0),
            reverse=True,
        )[:3]
        lines.append("")
        lines.append("Top leads:")
        for lead in top:
            score = lead.get("score", {})
            reason = (score.get("reasoning") or "").splitlines()[0].strip()
            if len(reason) > 140:
                reason = reason[:137] + "..."
            lines.append(
                f"- {lead.get('company_name', 'Unknown')} "
                f"({score.get('overall_score', '?')}/5): {reason}"
            )
    return "\n".join(lines)


def send_message(token: str, chat_id: str, text: str) -> None:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        resp.read()


def send_document(token: str, chat_id: str, filepath: Path, caption: str = "") -> None:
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


def main() -> int:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        print(
            "TELEGRAM_BOT_TOKEN and/or TELEGRAM_CHAT_ID secrets are not set — "
            "skipping Telegram notification. Add them under repo Settings -> "
            "Secrets and variables -> Actions to enable this."
        )
        return 0

    output_dir = Path(os.environ.get("OUTPUT_DIR", "output"))
    pipeline_outcome = os.environ.get("PIPELINE_OUTCOME", "unknown")
    run_context = os.environ.get("RUN_CONTEXT", "").strip()
    run_url = os.environ.get("RUN_URL", "").strip()

    header = f"Lead Hunter run — {run_context}" if run_context else "Lead Hunter run"

    json_file = latest_file(output_dir, "leads_*.json")
    csv_file = latest_file(output_dir, "leads_*.csv")

    if pipeline_outcome != "success":
        text = f"{header}\nFAILED (job status: {pipeline_outcome}) — check the workflow logs for details."
    elif json_file is None:
        text = f"{header}\nCompleted, but no output file was found."
    else:
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            text = f"{header}\nCompleted, but the output file could not be read: {exc}"
            data = None

        if data is not None:
            leads = data.get("leads", [])
            if not leads:
                text = f"{header}\nCompleted with 0 leads found."
            else:
                text = build_summary(data, header)

    if run_url:
        text += f"\n\n{run_url}"

    try:
        send_message(token, chat_id, text)
    except urllib.error.URLError as exc:
        print(f"Failed to send Telegram message: {exc}", file=sys.stderr)
        return 1

    if csv_file is not None:
        try:
            send_document(token, chat_id, csv_file, caption=f"{header} — CSV export")
        except urllib.error.URLError as exc:
            print(f"Failed to send Telegram document: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
