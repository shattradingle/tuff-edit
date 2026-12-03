"""Contact-strip rendering: N evenly spaced square frames in one row."""

from __future__ import annotations

import tempfile
from pathlib import Path

from tuff_edit.media import MediaError, ffprobe, run

TILE_TIMEOUT = 120


def frame_times(duration: float, count: int = 4) -> tuple[float, ...]:
    """Midpoints of equal slices; avoids black first/last frames."""
    if duration <= 0 or count <= 0:
        raise MediaError(f"invalid strip request: duration={duration} count={count}")
    return tuple(duration * (i + 0.5) / count for i in range(count))


def _grab(source: Path, dest: Path, at: float, tile: int) -> Path:
    vf = f"scale={tile}:{tile}:force_original_aspect_ratio=increase,crop={tile}:{tile}"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-ss",
        f"{at:.3f}",
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-vf",
        vf,
        str(dest),
    ]
    try:
        run(cmd, timeout=TILE_TIMEOUT)
    except MediaError as exc:
        raise MediaError(f"frame grab failed at {at:.2f}s: {exc}") from exc
    if not dest.exists() or dest.stat().st_size == 0:
        raise MediaError(f"frame grab produced no file at {at:.2f}s")
    return dest


def make_strip(source: Path, dest: Path, *, count: int = 4, tile: int = 360) -> Path:
    if not source.exists():
        raise MediaError(f"video not found: {source}")
    best = ffprobe(source)
    times = frame_times(best.duration, count)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tuff_strip_") as tmp:
        frames = [_grab(source, Path(tmp) / f"f{i}.png", at, tile) for i, at in enumerate(times)]
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
        for frame in frames:
            cmd += ["-i", str(frame)]
        cmd += [
            "-filter_complex",
            f"hstack=inputs={count}",
            "-frames:v",
            "1",
            str(dest),
        ]
        run(cmd, timeout=TILE_TIMEOUT)
    if not dest.exists() or dest.stat().st_size == 0:
        raise MediaError(f"strip assembly produced no file: {dest}")
    return dest
