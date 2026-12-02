import json
from pathlib import Path
from typing import Annotated, Optional

import typer

from snipr import download as dl
from snipr import highlights as hl
from snipr import transcribe as tr
from snipr.config import video_dir

app = typer.Typer(no_args_is_help=True, add_completion=False)

Model = Annotated[str, typer.Option(help="Whisper model: tiny, base, small, medium...")]
Device = Annotated[str, typer.Option(help="auto, cuda or cpu")]
Lang = Annotated[Optional[str], typer.Option("--lang", help="Force language (e.g. pt)")]
Top = Annotated[int, typer.Option("--top", help="Number of clip candidates")]


@app.command()
def download(url: str) -> None:
    """Download a video and its metadata."""
    out = dl.download(url)
    typer.echo(out)


@app.command()
def transcribe(
    video_id: str, model: Model = tr.DEFAULT_MODEL, device: Device = "auto", lang: Lang = None
) -> None:
    """Transcribe an already downloaded video."""
    _transcribe(video_dir(video_id), model, device, lang)


@app.command()
def highlights(video_id: str, top: Top = hl.TOP_N) -> None:
    """Find the best clip candidates of a transcribed video."""
    _highlights(video_dir(video_id), top)


@app.command()
def clip(
    url: str,
    model: Model = tr.DEFAULT_MODEL,
    device: Device = "auto",
    lang: Lang = None,
    top: Top = hl.TOP_N,
) -> None:
    """Run the pipeline for a single link (download, transcribe, highlights)."""
    out = dl.download(url)
    _transcribe(out, model, device, lang)
    _highlights(out, top)


def _transcribe(vdir: Path, model: str, device: str, lang: str | None) -> None:
    if not (vdir / "video.mp4").exists():
        raise typer.BadParameter(f"video not found in {vdir}")
    device = tr.resolve_device(device)
    typer.echo(f"transcribing with {model} on {device}...")
    out = tr.transcribe(vdir, model, device, lang)
    typer.echo(out)


def _highlights(vdir: Path, top: int) -> None:
    if not (vdir / "transcript.json").exists():
        raise typer.BadParameter(f"transcript not found in {vdir}")
    out = hl.find_highlights(vdir, top)
    for c in json.loads(out.read_text())["candidates"]:
        span = f"{_mmss(c['start'])}-{_mmss(c['end'])}"
        typer.echo(f"{span}  ({c['duration']:.0f}s)  score={c['score']:.3f}  {c['text'][:60]}")
    typer.echo(out)


def _mmss(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"
