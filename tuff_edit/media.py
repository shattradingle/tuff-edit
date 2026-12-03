"""Thin ffmpeg/ffprobe boundary plus atomic JSON I/O."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tuff_edit.models import MediaError, Probe, Recipe, TuffError, recipe_from_dict

SCENE_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
DEFAULT_TIMEOUT = 180


def run(cmd: Sequence[str], timeout: float = DEFAULT_TIMEOUT) -> subprocess.CompletedProcess[bytes]:
    """Run a subprocess with an explicit timeout; keep stderr for diagnostics."""
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"timeout after {timeout}s: {cmd[0]}") from exc
    except OSError as exc:
        raise MediaError(f"cannot execute {cmd[0]}: {exc}") from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-4:]
        raise MediaError(f"{cmd[0]} exited {proc.returncode}: {' | '.join(tail)}")
    return proc


def ffprobe(path: Path, timeout: float = 60) -> Probe:
    proc = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout=timeout,
    )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe returned invalid JSON for {path}") from exc
    return parse_probe(data)


def parse_probe(data: object) -> Probe:
    """Strictly parse ffprobe JSON; no chained .get() on untrusted data."""
    if not isinstance(data, dict) or "streams" not in data:
        raise MediaError("ffprobe JSON has no streams")
    streams = data["streams"]
    fmt = data.get("format")
    if not isinstance(streams, list) or not isinstance(fmt, dict):
        raise MediaError("ffprobe JSON has malformed streams/format")
    video = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"),
        None,
    )
    if video is None:
        raise MediaError("no video stream")
    audio_stream = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"),
        None,
    )
    try:
        num, den = str(video["r_frame_rate"]).split("/")
        fps = float(num) / float(den)
        duration = float(fmt["duration"])
        width = int(video["width"])
        height = int(video["height"])
        bitrate = int(fmt.get("bit_rate", 0)) // 1000
        nb_frames = int(video["nb_frames"]) if "nb_frames" in video else None
        channels = int(audio_stream.get("channels", 0)) if audio_stream else 0
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise MediaError("ffprobe JSON lacks usable duration/fps/size") from exc
    if duration <= 0 or fps <= 0 or width <= 0 or height <= 0:
        raise MediaError("ffprobe reported non-positive media values")
    return Probe(
        duration,
        fps,
        width,
        height,
        bitrate,
        audio_stream is not None,
        nb_frames,
        channels,
    )


def scene_cuts(path: Path, threshold: float = 0.25, timeout: float = 180) -> list[float]:
    proc = run(
        [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            str(path),
            "-filter:v",
            f"select='gt(scene,{threshold})',showinfo",
            "-an",
            "-f",
            "null",
            "-",
        ],
        timeout=timeout,
    )
    return parse_scene_log(proc.stderr.decode("utf-8", "replace"))


def parse_scene_log(text: str) -> list[float]:
    cuts: list[float] = []
    for line in text.splitlines():
        match = SCENE_RE.search(line)
        if match:
            cuts.append(float(match.group(1)))
    return cuts


def clean_cuts(cuts: Sequence[float], min_gap: float = 0.12) -> list[float]:
    """Collapse double hits from dissolves/flashes into one cut."""
    out: list[float] = []
    for cut in sorted(cuts):
        if not out or cut - out[-1] > min_gap:
            out.append(cut)
    return out


def decode_gray(
    path: Path,
    start: float,
    duration: float,
    fps: float,
    width: int = 160,
    height: int = 90,
    timeout: float = 45,
) -> np.ndarray:
    proc = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(path),
            "-t",
            f"{duration:.3f}",
            "-an",
            "-vf",
            f"fps={fps},scale={width}:{height},format=gray",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        timeout=timeout,
    )
    frame_bytes = width * height
    count = len(proc.stdout) // frame_bytes
    if count == 0:
        raise MediaError(f"no frames decoded at {start:.2f}s from {path.name}")
    raw = np.frombuffer(proc.stdout[: count * frame_bytes], dtype=np.uint8)
    return raw.reshape(count, height, width).astype(np.float32) / 255.0


def decode_bgr(
    path: Path,
    start: float,
    duration: float,
    fps: float,
    width: int = 640,
    height: int = 360,
    timeout: float = 60,
) -> np.ndarray:
    """Decode a small BGR window for face detection, not for measurement."""
    proc = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(path),
            "-t",
            f"{duration:.3f}",
            "-an",
            "-vf",
            f"fps={fps},scale={width}:{height}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ],
        timeout=timeout,
    )
    frame_bytes = width * height * 3
    count = len(proc.stdout) // frame_bytes
    if count == 0:
        raise MediaError(f"no frames decoded at {start:.2f}s from {path.name}")
    raw = np.frombuffer(proc.stdout[: count * frame_bytes], dtype=np.uint8)
    return raw.reshape(count, height, width, 3)


def _decode_audio_cmd(path: Path, sample_rate: int, *, pan_fallback: bool) -> list[str]:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn"]
    if pan_fallback:
        # Some H.264/AAC mobile exports tag stereo streams as LFE+LFE2; swr refuses
        # that layout, so downmix explicitly instead of letting -ac trip the resampler.
        cmd += ["-af", "pan=mono|c0=0.5*c0+0.5*c1"]
    else:
        cmd += ["-ac", "1"]
    cmd += ["-ar", str(sample_rate), "-f", "s16le", "-"]
    return cmd


def decode_audio(path: Path, sample_rate: int = 16000, timeout: float = 90) -> np.ndarray:
    try:
        proc = run(_decode_audio_cmd(path, sample_rate, pan_fallback=False), timeout)
    except MediaError:
        proc = run(_decode_audio_cmd(path, sample_rate, pan_fallback=True), timeout)
    if len(proc.stdout) < 2048:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _extract_audio_cmd(path: Path, out: Path, *, pan_fallback: bool) -> list[str]:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn"]
    cmd += ["-af", "pan=stereo|c0=c0|c1=c1"] if pan_fallback else ["-ac", "2"]
    cmd += ["-ar", "48000", "-c:a", "aac", "-b:a", "192k", str(out)]
    return cmd


def extract_audio(path: Path, out: Path, timeout: float = 120) -> None:
    if out.exists() and out.stat().st_size > 1024:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        run(_extract_audio_cmd(path, out, pan_fallback=False), timeout)
    except MediaError:
        run(_extract_audio_cmd(path, out, pan_fallback=True), timeout)
    if not out.exists() or out.stat().st_size <= 1024:
        raise MediaError(f"audio extraction produced no data: {out}")


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TuffError(f"missing file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise TuffError(f"invalid JSON: {path}") from exc


def load_recipe(path: Path) -> Recipe:
    recipe = recipe_from_dict(read_json(path))
    if not Path(recipe.audio).is_file():
        raise TuffError(f"recipe audio missing: {recipe.audio}")
    return recipe
