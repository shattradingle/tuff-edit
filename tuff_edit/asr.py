"""Local ASR boundary: faster-whisper on CPU + typed transcripts.

faster-whisper 1.2.1 cannot decode via PyAV 19 (signature
mismatch), so audio always goes through media.py's ffmpeg helpers instead.
"""

from __future__ import annotations

import json
import os
import tempfile
import wave
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from tuff_edit.media import MediaError, ffprobe, run
from tuff_edit.media import write_json_atomic as _write_json
from tuff_edit.models import TuffError

SAMPLE_RATE = 16000
CHUNK_SECONDS = 1200.0


class AsrError(TuffError):
    """ffmpeg/whisper/cache failure or an unusable transcript document."""


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    source: str
    model: str
    language: str
    duration: float
    segments: tuple[Segment, ...]

    @property
    def text(self) -> str:
        return " ".join(segment.text for segment in self.segments).strip()

    def has_speech(self, min_chars: int = 3) -> bool:
        return len(self.text) >= min_chars

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "model": self.model,
            "language": self.language,
            "duration": round(self.duration, 3),
            "text": self.text,
            "segments": [
                {"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text}
                for s in self.segments
            ],
        }

    def srt(self) -> str:
        blocks = [
            f"{i}\n{_srt_ts(s.start)} --> {_srt_ts(s.end)}\n{s.text}\n"
            for i, s in enumerate(self.segments, start=1)
        ]
        return "\n".join(blocks)


def _srt_ts(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def segment_from_dict(raw: dict[str, Any]) -> Segment:
    try:
        start = float(raw["start"])
        end = float(raw["end"])
        text = str(raw["text"]).strip()
    except (KeyError, TypeError, ValueError) as exc:
        raise AsrError(f"malformed segment: {raw!r}") from exc
    if end < start:
        raise AsrError(f"segment ends before it starts: {raw!r}")
    return Segment(start=start, end=end, text=text)


def transcript_from_dict(raw: dict[str, Any]) -> Transcript:
    try:
        source = str(raw["source"])
        model = str(raw["model"])
        language = str(raw.get("language", ""))
        duration = float(raw.get("duration", 0.0))
        raw_segments = raw["segments"]
    except (KeyError, TypeError, ValueError) as exc:
        raise AsrError("transcript document is missing required keys") from exc
    if not isinstance(raw_segments, list):
        raise AsrError("transcript 'segments' must be a list")
    return Transcript(
        source=source,
        model=model,
        language=language,
        duration=duration,
        segments=tuple(segment_from_dict(item) for item in raw_segments),
    )


def load_transcript(path: Path) -> Transcript:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AsrError(f"cannot read transcript {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise AsrError(f"transcript {path} is not a JSON object")
    return transcript_from_dict(raw)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except OSError as exc:
        raise AsrError(f"cannot write {path}: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)


def write_transcript(path: Path, transcript: Transcript) -> None:
    _write_json(path, transcript.to_dict())
    srt_path = path.with_suffix(".srt")
    write_text_atomic(srt_path, transcript.srt())
    # mkstemp creates 0600; transcripts are meant to be readable by the harness.
    for target in (path, srt_path):
        target.chmod(0o644)


def read_wav(path: Path) -> np.ndarray:
    try:
        with wave.open(str(path), "rb") as handle:
            frames = handle.getnframes()
            raw = handle.readframes(frames)
    except (OSError, EOFError, wave.Error) as exc:
        raise AsrError(f"cannot decode wav {path}: {exc}") from exc
    if frames == 0 or len(raw) < SAMPLE_RATE:
        raise AsrError(f"wav too short to transcribe: {path}")
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _wav_cmd(
    source: Path,
    dest: Path,
    start: float,
    duration: float | None,
    *,
    pan_fallback: bool,
) -> list[str]:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(source), "-vn"]
    if pan_fallback:
        # Some H.264/AAC mobile exports tag stereo streams as LFE+LFE2, which swr
        # refuses to downmix; explicit pan coefficients bypass channel-layout parsing.
        cmd += ["-af", "pan=mono|c0=0.5*c0+0.5*c1"]
    else:
        cmd += ["-ac", "1"]
    cmd += ["-ar", str(SAMPLE_RATE)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-c:a", "pcm_s16le", str(dest)]
    return cmd


def extract_wav(
    source: Path, dest: Path, *, start: float = 0.0, duration: float | None = None
) -> Path:
    try:
        run(_wav_cmd(source, dest, start, duration, pan_fallback=False), timeout=1800)
        return dest
    except MediaError as first:
        try:
            run(_wav_cmd(source, dest, start, duration, pan_fallback=True), timeout=1800)
        except MediaError as second:
            raise AsrError(f"{first}; pan fallback failed: {second}") from second
    return dest


def load_model(
    model: str,
    *,
    compute_type: str = "int8",
    cpu_threads: int = 8,
    download_root: str | None = None,
) -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise AsrError("faster_whisper is not installed in this interpreter") from exc
    try:
        return WhisperModel(
            model,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            download_root=download_root,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise AsrError(f"cannot load whisper model {model}: {exc}") from exc


def _decode(
    model: Any,
    audio: np.ndarray,
    *,
    language: str | None,
    vad_filter: bool,
    beam_size: int,
) -> tuple[tuple[Segment, ...], str]:
    try:
        raw_segments, info = model.transcribe(
            audio,
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
        )
        segments = tuple(
            Segment(start=float(s.start), end=float(s.end), text=s.text.strip())
            for s in raw_segments
            if s.text.strip()
        )
    except (RuntimeError, ValueError, MemoryError) as exc:
        raise AsrError(f"whisper decode failed: {exc}") from exc
    return segments, str(info.language)


def splice_tail(base: Transcript, tail: Transcript, from_sec: float) -> Transcript:
    """Replace everything at/after from_sec with a higher-quality re-decode."""
    if from_sec < 0 or from_sec > base.duration:
        raise AsrError(f"splice point {from_sec} outside transcript duration")
    label = base.model if base.model == tail.model else f"{base.model}+{tail.model}"
    head = tuple(s for s in base.segments if s.end <= from_sec)
    rest = tuple(
        Segment(start=s.start, end=s.end, text=s.text) for s in tail.segments if s.start >= from_sec
    )
    return replace(base, segments=head + rest, model=label)


def transcribe_file(
    source: Path,
    model: Any,
    model_name: str,
    *,
    language: str | None = "en",
    vad_filter: bool = True,
    beam_size: int = 1,
    chunk_seconds: float = CHUNK_SECONDS,
    on_progress: Callable[[float, float], None] | None = None,
) -> Transcript:
    """Transcribe in chunks so a feature-length file never sits in RAM at once."""
    if not source.exists():
        raise AsrError(f"source media not found: {source}")
    try:
        total = ffprobe(source).duration
    except MediaError as exc:
        raise AsrError(str(exc)) from exc
    all_segments: list[Segment] = []
    detected = language or ""
    with tempfile.TemporaryDirectory(prefix="tuff_asr_") as tmp:
        offset = 0.0
        while offset < total:
            span = min(chunk_seconds, total - offset)
            wav = Path(tmp) / f"chunk_{int(offset)}.wav"
            extract_wav(source, wav, start=offset, duration=span)
            segments, detected = _decode(
                model,
                read_wav(wav),
                language=language,
                vad_filter=vad_filter,
                beam_size=beam_size,
            )
            all_segments.extend(
                Segment(start=s.start + offset, end=s.end + offset, text=s.text) for s in segments
            )
            wav.unlink(missing_ok=True)
            offset += span
            if on_progress is not None:
                on_progress(offset, total)
    return Transcript(
        source=str(source),
        model=model_name,
        language=detected,
        duration=total,
        segments=tuple(all_segments),
    )
