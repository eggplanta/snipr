import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("SNIPR_DATA_DIR", "data"))
VIDEOS_DIR = DATA_DIR / "videos"
DATASET_DIR = DATA_DIR / "dataset"
MAX_HEIGHT = 1080


def video_dir(video_id: str) -> Path:
    return VIDEOS_DIR / video_id


def media_path(vdir: Path) -> Path:
    candidates = [vdir / "video.mp4", *sorted(vdir.glob("audio.*"))]
    return next((p for p in candidates if p.exists()), candidates[0])
