"""ffmpeg segment/concat renderers and profile-specific colour grades."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from tuff_edit.edit import Plan
from tuff_edit.media import run
from tuff_edit.models import BuildError

TEAL = [
    "eq=contrast=1.12:brightness=0.022:saturation=0.74:gamma=1.16",
    "curves=all='0/0 0.04/0.02 0.15/0.17 0.5/0.60 0.86/0.95 1/1'",
    "unsharp=5:5:0.48:3:3:0.0",
    (
        "colorbalance=rs=-0.02:gs=0.012:bs=0.065:rm=-0.01:gm=0.008:bm=0.03"
        ":rh=-0.02:gh=0.012:bh=0.025"
    ),
    "vignette=angle=PI/6",
]
NEUTRAL = [
    "eq=contrast=1.08:brightness=0.020:saturation=0.95:gamma=1.08",
    "curves=all='0/0 0.06/0.05 0.5/0.56 0.9/0.94 1/1'",
    "unsharp=5:5:0.40:3:3:0.0",
    "vignette=angle=PI/7",
]
VIVID = [
    "eq=contrast=1.10:brightness=0.030:saturation=1.18:gamma=1.05",
    "curves=all='0/0 0.06/0.05 0.5/0.57 0.9/0.95 1/1'",
    "unsharp=5:5:0.42:3:3:0.0",
    "vignette=angle=PI/8",
]
GRADES = {"teal": TEAL, "neutral": NEUTRAL, "vivid": VIVID}


def grade_filters(grade: str) -> list[str]:
    if grade not in GRADES:
        raise BuildError(f"unknown grade {grade!r} (teal|neutral|vivid)")
    return list(GRADES[grade])


def render_video(
    source: Path,
    out: Path,
    start: float,
    duration: float,
    frames: int,
    vf: str,
    fps: int,
    timeout: float = 240,
) -> None:
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(source),
            "-t",
            f"{duration + 0.35:.3f}",
            "-an",
            "-vf",
            vf,
            "-frames:v",
            str(frames),
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(fps * 2),
            str(out),
            "-y",
        ],
        timeout=timeout,
    )
    if not out.is_file() or out.stat().st_size < 1024:
        raise BuildError(f"segment produced no video: {out.name}")


def _flash_boxes(times: Sequence[float], fps: int) -> str:
    return ",".join(
        "drawbox=x=0:y=0:w=iw:h=ih:color=white@0.55:t=fill"
        f":enable='between(t,{t:.3f},{t + 2.0 / fps:.3f})'"
        for t in times
    )


def _escape_filter_path(path: Path) -> str:
    """Escape characters that ffmpeg's filtergraph parser treats as delimiters."""
    raw = path.as_posix().replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return f"'{raw}'"


def grade_filter(plan: Plan, ass_path: Path, fps: int) -> str:
    parts = grade_filters(plan.grade)
    flashes = _flash_boxes([plan.hook_len + t for t in plan.majors], fps)
    if flashes:
        parts.append(flashes)
    parts.append("fade=t=in:st=0:d=0.22")
    parts.append(f"fade=t=out:st={max(0.0, plan.final - 0.9):.3f}:d=0.9")
    parts.append(f"ass={_escape_filter_path(ass_path)}")
    return ",".join(parts)


def assemble(
    tmp: Path,
    plan: Plan,
    segments: Sequence[Path],
    audio: Path,
    ass_path: Path,
    out: Path,
    fps: int,
    timeout: float = 600,
) -> None:
    list_file = tmp / "segments.txt"
    list_file.write_text(
        "".join(f"file '{path.as_posix()}'\n" for path in segments),
        encoding="utf-8",
    )
    staged = tmp / "final.mp4"
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-i",
            str(audio),
            "-vf",
            grade_filter(plan, ass_path, fps),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-t",
            f"{plan.final:.3f}",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(staged),
            "-y",
        ],
        timeout=timeout,
    )
    if not staged.is_file() or staged.stat().st_size < 10_000:
        raise BuildError("final render produced no usable video")
    os.replace(staged, out)
