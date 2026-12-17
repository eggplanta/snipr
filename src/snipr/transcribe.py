import ctypes
import json
import subprocess
import time
from pathlib import Path

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel

from snipr.config import media_path

SAMPLE_RATE = 16000
DEFAULT_MODEL = "small"
COMPUTE_TYPE = "int8"


def load_audio(path: Path) -> np.ndarray:
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def _load_cublas() -> bool:
    # ctranslate2 4.x wheels link cuBLAS 12
    try:
        import nvidia.cublas

        lib_dir = Path(nvidia.cublas.__path__[0]) / "lib"
        for name in ("libcublasLt.so.12", "libcublas.so.12"):
            ctypes.CDLL(str(lib_dir / name), mode=ctypes.RTLD_GLOBAL)
        return True
    except (ImportError, OSError):
        pass
    try:
        ctypes.CDLL("libcublas.so.12", mode=ctypes.RTLD_GLOBAL)
        return True
    except OSError:
        return False


def cuda_usable() -> bool:
    return ctranslate2.get_cuda_device_count() > 0 and _load_cublas()


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if cuda_usable() else "cpu"


def load_model(model_name: str = DEFAULT_MODEL, device: str = "auto") -> WhisperModel:
    return WhisperModel(model_name, device=resolve_device(device), compute_type=COMPUTE_TYPE)


def transcribe(
    video_dir: Path,
    model_name: str = DEFAULT_MODEL,
    device: str = "auto",
    language: str | None = None,
    model: WhisperModel | None = None,
) -> Path:
    device = resolve_device(device)
    audio = load_audio(media_path(video_dir))

    started = time.perf_counter()
    model = model or WhisperModel(model_name, device=device, compute_type=COMPUTE_TYPE)
    segments, info = model.transcribe(
        audio, language=language, word_timestamps=True, vad_filter=True
    )
    result = {
        "model": model_name,
        "device": device,
        "compute_type": COMPUTE_TYPE,
        "language": info.language,
        "language_probability": round(info.language_probability, 3),
        "duration": round(info.duration, 3),
        "segments": [
            {
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "text": s.text.strip(),
                "words": [
                    {
                        "start": round(w.start, 3),
                        "end": round(w.end, 3),
                        "word": w.word.strip(),
                        "probability": round(w.probability, 3),
                    }
                    for w in s.words or []
                ],
            }
            for s in segments
        ],
    }
    result["elapsed"] = round(time.perf_counter() - started, 2)

    out = video_dir / "transcript.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return out
