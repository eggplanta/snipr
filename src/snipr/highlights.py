import json
from pathlib import Path

import numpy as np

from snipr.config import media_path
from snipr.transcribe import SAMPLE_RATE, load_audio

MIN_LEN = 15.0
MAX_LEN = 60.0
IDEAL_LEN = (30.0, 50.0)
HOOK_SECONDS = 3.0
PAUSE = 0.6
TOP_N = 5
CONNECTIVE_PENALTY = 0.15
CONNECTIVES = {
    "mas", "que", "e", "então", "entao", "porque", "aí", "ai", "tipo", "só", "so",
    "ou", "nem", "pois", "porém", "logo", "também", "tambem", "daí", "dai",
}
WEIGHTS = {"heatmap": 0.45, "energy": 0.2, "hook": 0.15, "length": 0.2}


def heatmap_curve(heatmap: list[dict] | None, n: int) -> np.ndarray | None:
    if not heatmap:
        return None
    curve = np.zeros(n)
    for h in heatmap:
        a = int(h["start_time"])
        b = max(int(np.ceil(h["end_time"])), a + 1)
        curve[a:b] = np.maximum(curve[a:b], h["value"])
    return curve


def energy_curve(audio: np.ndarray, n: int) -> np.ndarray:
    frames = np.pad(audio[: n * SAMPLE_RATE], (0, max(0, n * SAMPLE_RATE - len(audio))))
    rms = np.sqrt((frames.reshape(n, SAMPLE_RATE) ** 2).mean(axis=1))
    return rms.argsort().argsort() / max(n - 1, 1)


def window_mean(cum: np.ndarray, start: float, end: float) -> float:
    a, b = int(start), max(int(np.ceil(end)), int(start) + 1)
    b = min(b, len(cum) - 1)
    return float((cum[b] - cum[a]) / max(b - a, 1))


def utterances(words: list[dict]) -> list[dict]:
    if not words:
        return []
    groups, cur = [], [words[0]]
    for prev, w in zip(words, words[1:]):
        if w["start"] - prev["end"] >= PAUSE or prev["word"][-1:] in ".?!":
            groups.append(cur)
            cur = []
        cur.append(w)
    groups.append(cur)
    return [
        {"start": g[0]["start"], "end": g[-1]["end"], "text": " ".join(w["word"] for w in g)}
        for g in groups
    ]


def length_score(d: float) -> float:
    lo, hi = IDEAL_LEN
    if d < lo:
        return max(0.0, (d - MIN_LEN) / (lo - MIN_LEN))
    if d > hi:
        return max(0.0, (MAX_LEN - d) / (MAX_LEN - hi))
    return 1.0


def starts_with_connective(text: str) -> bool:
    first = text.split(maxsplit=1)[0] if text else ""
    return first.strip(".,!?;:\"'").lower() in CONNECTIVES


def windows(units: list[dict]):
    for i, s in enumerate(units):
        for e in units[i:]:
            length = e["end"] - s["start"]
            if length > MAX_LEN:
                break
            if length >= MIN_LEN:
                yield i, s["start"], e["end"]


def hook_rate(words: list[dict], start: float) -> float:
    limit = start + HOOK_SECONDS
    return sum(1 for w in words if start <= w["start"] < limit) / HOOK_SECONDS


def pick(cands: list[dict], top_n: int) -> list[dict]:
    kept = []
    for c in sorted(cands, key=lambda c: c["score"], reverse=True):
        if all(c["end"] <= k["start"] or c["start"] >= k["end"] for k in kept):
            kept.append(c)
        if len(kept) == top_n:
            break
    return kept


def find_highlights(video_dir: Path, top_n: int = TOP_N) -> Path:
    info = json.loads((video_dir / "info.json").read_text())
    transcript = json.loads((video_dir / "transcript.json").read_text())
    words = [w for s in transcript["segments"] for w in s["words"]]
    units = utterances(words)

    audio = load_audio(media_path(video_dir))
    n = max(int(np.ceil(len(audio) / SAMPLE_RATE)), 1)

    curves = {"energy": energy_curve(audio, n)}
    heat = heatmap_curve(info.get("heatmap"), n)
    if heat is not None:
        curves["heatmap"] = heat
    cums = {k: np.concatenate(([0.0], np.cumsum(v))) for k, v in curves.items()}

    weights = {k: w for k, w in WEIGHTS.items() if k in curves or k in ("hook", "length")}
    total = sum(weights.values())
    weights = {k: w / total for k, w in weights.items()}

    cands = []
    for i, start, end in windows(units):
        c = {"start": start, "end": end, "duration": round(end - start, 3)}
        for k, cum in cums.items():
            c[k] = window_mean(cum, start, end)
        c["hook"] = hook_rate(words, start)
        c["length"] = length_score(end - start)
        c["text"] = units[i]["text"]
        cands.append(c)

    max_hook = max((c["hook"] for c in cands), default=0) or 1
    for c in cands:
        c["hook"] /= max_hook
        c["score"] = sum(weights[k] * c[k] for k in weights)
        if starts_with_connective(c["text"]):
            c["score"] -= CONNECTIVE_PENALTY
        for k in ("score", *weights):
            c[k] = round(c[k], 3)

    result = {"weights": weights, "candidates": pick(cands, top_n)}
    out = video_dir / "candidates.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return out
