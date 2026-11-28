import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("SNIPR_DATA_DIR", "data"))
VIDEOS_DIR = DATA_DIR / "videos"
MAX_HEIGHT = 1080


def video_dir(video_id: str) -> Path:
    return VIDEOS_DIR / video_id
