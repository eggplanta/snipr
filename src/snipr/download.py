import json
from pathlib import Path

import yt_dlp

from snipr.config import MAX_HEIGHT, VIDEOS_DIR, video_dir

INFO_FIELDS = (
    "id",
    "title",
    "channel",
    "channel_id",
    "uploader",
    "upload_date",
    "duration",
    "webpage_url",
    "license",
    "language",
    "view_count",
    "like_count",
    "width",
    "height",
    "fps",
    "chapters",
    "heatmap",
)


def download(url: str, max_height: int = MAX_HEIGHT, quiet: bool = False) -> Path:
    opts = {
        "format": "bv*+ba/b",
        "format_sort": [f"res:{max_height}", "vcodec:h264", "ext:mp4:m4a"],
        "merge_output_format": "mp4",
        "outtmpl": str(VIDEOS_DIR / "%(id)s" / "video.%(ext)s"),
        "noplaylist": True,
        "quiet": quiet,
        "noprogress": quiet,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)

    out = video_dir(info["id"])
    meta = {k: info.get(k) for k in INFO_FIELDS}
    (out / "info.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return out
