import json
import time
from datetime import date, datetime
from pathlib import Path

import yt_dlp

from snipr import transcribe as tr
from snipr.config import DATASET_DIR
from snipr.download import INFO_FIELDS

MIN_AGE_DAYS = 30
MIN_DURATION = 180
MAX_DURATION = 7200
MIN_VIEWS = 50_000
SKIP_FILE = DATASET_DIR / "skipped.json"
SCAN_FACTOR = 10
SCAN_EXTRA = 50
POLITE = {"sleep_interval_requests": 1, "sleep_interval": 3, "max_sleep_interval": 8}


def channel_videos(channel_url: str, limit: int) -> list[dict]:
    url = channel_url.rstrip("/")
    if not url.endswith(("/videos", "/streams")):
        url += "/videos"
    opts = {"extract_flat": "in_playlist", "playlistend": limit, "quiet": True, **POLITE}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return [e for e in info.get("entries") or [] if e.get("id")]


def skip_reason(info: dict) -> str | None:
    duration = info.get("duration") or 0
    if not MIN_DURATION <= duration <= MAX_DURATION:
        return f"duration {duration}s"
    uploaded = info.get("upload_date")
    if uploaded:
        age = (date.today() - datetime.strptime(uploaded, "%Y%m%d").date()).days
        if age < MIN_AGE_DAYS:
            return f"too recent ({age}d)"
    if not info.get("heatmap"):
        return "no heatmap"
    return None


def prefilter(entry: dict) -> str | None:
    duration = entry.get("duration")
    if duration and not MIN_DURATION <= duration <= MAX_DURATION:
        return f"duration {duration}s"
    views = entry.get("view_count")
    if views is not None and views < MIN_VIEWS:
        return f"few views ({views})"
    ts = entry.get("timestamp")
    if ts and (time.time() - ts) / 86400 < MIN_AGE_DAYS:
        return "too recent"
    return None


def load_skipped() -> dict[str, str]:
    return json.loads(SKIP_FILE.read_text()) if SKIP_FILE.exists() else {}


def fetch(video_id: str) -> tuple[Path | None, str | None]:
    out = DATASET_DIR / video_id
    opts = {
        "format": "ba[ext=m4a]/ba",
        "outtmpl": str(out / "audio.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        **POLITE,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        reason = skip_reason(info)
        if reason:
            return None, reason
        ydl.process_ie_result(info, download=True)
    meta = {k: info.get(k) for k in INFO_FIELDS}
    (out / "info.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return out, None


def collect(channels: list[str], per_channel: int, model, language: str | None, log=print) -> dict:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    skipped = load_skipped()
    stats = {"done": 0, "new": 0, "skipped": 0, "failed": 0}

    for channel in channels:
        entries = channel_videos(channel, per_channel * SCAN_FACTOR + SCAN_EXTRA)
        log(f"{channel}: scanning {len(entries)} videos")
        got = 0
        for e in entries:
            if got >= per_channel:
                break
            vid = e["id"]
            if (DATASET_DIR / vid / "transcript.json").exists():
                stats["done"] += 1
                got += 1
                continue
            if vid in skipped:
                stats["skipped"] += 1
                continue
            if prefilter(e):
                stats["skipped"] += 1
                continue
            try:
                out, reason = fetch(vid)
                if reason:
                    if not reason.startswith("too recent"):
                        skipped[vid] = reason
                    stats["skipped"] += 1
                    log(f"  skip {vid}: {reason}")
                    continue
                tr.transcribe(out, model=model, language=language)
                stats["new"] += 1
                got += 1
                log(f"  ok   {vid}: {e.get('title', '')[:60]}")
            except Exception as exc:
                stats["failed"] += 1
                log(f"  fail {vid}: {exc}")
            finally:
                SKIP_FILE.write_text(json.dumps(skipped, indent=2))
    return stats
