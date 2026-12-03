"""Speech-block hooks: ASR/json planning, spliced audio, ASS captions, video spans."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tuff_edit.asr import Transcript

DEFAULT_GAP = 0.12

_WS = re.compile(r"\s+")


class HookError(RuntimeError):
    """The hook spans, cues or spliced audio are unusable."""


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class CueSpec:
    offset: float
    duration: float
    text: str
    peak: bool = False


@dataclass(frozen=True)
class SpeechBlock:
    start: float
    end: float
    cues: tuple[CueSpec, ...]

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Hook:
    start: float
    end: float
    duration: float
    gap: float
    blocks: tuple[SpeechBlock, ...]
    cues: tuple[Cue, ...]
    subtitle: str


def _norm(text: str) -> str:
    return _WS.sub(" ", text.lower()).strip()


def plan_hook_blocks(blocks: tuple[SpeechBlock, ...], gap: float = DEFAULT_GAP) -> Hook:
    """Map spliced block time onto subtitle cues without any dead air."""
    if gap < 0.0:
        raise HookError(f"gap must be >= 0, got {gap}")
    if not blocks:
        raise HookError("hook needs at least one speech block")
    cues: list[Cue] = []
    cursor = 0.0
    for index, block in enumerate(blocks):
        if block.duration <= 0.0:
            raise HookError(f"block {index} has no duration")
        if not block.cues:
            raise HookError(f"block {index} has no cues")
        for cue in block.cues:
            if cue.offset < 0.0 or cue.duration <= 0.0:
                raise HookError(f"block {index} has an invalid cue window")
            if cue.offset + cue.duration > block.duration + 1e-3:
                raise HookError(f"block {index} cue runs past its audio")
            if not cue.text.strip():
                raise HookError(f"block {index} has an empty cue")
            cues.append(
                Cue(
                    start=round(cursor + cue.offset, 3),
                    end=round(cursor + cue.offset + cue.duration, 3),
                    text=cue.text.strip(),
                )
            )
        cursor += block.duration
        if index < len(blocks) - 1:
            cursor += gap
    if cues[0].start > 0.05:
        raise HookError("hook does not open on the first phoneme")
    peaks = tuple(spec.peak for block in blocks for spec in block.cues)
    if len(peaks) != len(cues):
        raise HookError("cue metadata drifted from planned cues")
    return Hook(
        start=round(blocks[0].start, 3),
        end=round(blocks[-1].end, 3),
        duration=round(cursor, 3),
        gap=gap,
        blocks=blocks,
        cues=tuple(cues),
        subtitle=" ".join(cue.text for cue in cues),
    )


def plan_hook(transcript: Transcript, start: float, end: float, gap: float = 0.0) -> Hook:
    """Clip transcript segments into a hook, keeping only voiced spans."""
    if not 0.0 <= start < end:
        raise HookError(f"invalid hook window: {start}..{end}")
    if transcript.duration and end > transcript.duration + 0.5:
        raise HookError(f"hook ends past transcript ({transcript.duration:.2f}s)")
    blocks: list[SpeechBlock] = []
    for segment in transcript.segments:
        if segment.end <= start or segment.start >= end:
            continue
        text = segment.text.strip()
        if not text:
            continue
        block_start = max(segment.start, start)
        block_end = min(segment.end, end)
        duration = block_end - block_start
        blocks.append(
            SpeechBlock(
                start=round(block_start, 3),
                end=round(block_end, 3),
                cues=(CueSpec(0.0, round(duration, 3), text, peak=False),),
            )
        )
    if not blocks:
        raise HookError(f"no dialogue in {start}..{end}")
    if end - start < 1.0:
        raise HookError("hook is too short for a spoken line")
    return plan_hook_blocks(tuple(blocks), gap=gap)


def blocks_from_transcript(
    transcript: Transcript,
    start: float,
    end: float,
    query: str | None = None,
) -> tuple[SpeechBlock, ...]:
    """Build SpeecBlocks from ASR timestamps instead of movie-specific constants."""
    if not 0.0 <= start < end:
        raise HookError(f"invalid hook window: {start}..{end}")
    needle = _norm(query) if query else ""
    selected = []
    for segment in transcript.segments:
        if segment.end <= start or segment.start >= end or not segment.text.strip():
            continue
        if needle and needle not in _norm(segment.text):
            continue
        selected.append(segment)
    if not selected:
        raise HookError(f"no transcript segments in {start:.2f}..{end:.2f}")
    blocks: list[SpeechBlock] = []
    for index, segment in enumerate(selected):
        block_start = max(segment.start, start)
        block_end = min(segment.end, end)
        duration = round(block_end - block_start, 3)
        blocks.append(
            SpeechBlock(
                start=round(block_start, 3),
                end=round(block_end, 3),
                cues=(
                    CueSpec(
                        0.0,
                        duration,
                        segment.text.strip(),
                        peak=index == len(selected) - 1,
                    ),
                ),
            )
        )
    return tuple(blocks)


def _number(mapping: dict[str, Any], key: str, where: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HookError(f"{where}: '{key}' must be a number")
    return float(value)


def _text(mapping: dict[str, Any], key: str, where: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise HookError(f"{where}: '{key}' must be non-empty text")
    return value.strip()


def _cue_from_dict(raw: object, where: str, block_len: float) -> CueSpec:
    if not isinstance(raw, dict):
        raise HookError(f"{where} must be an object")
    text = _text(raw, "text", where)
    offset = _number(raw, "offset", where) if "offset" in raw else 0.0
    duration = _number(raw, "duration", where) if "duration" in raw else block_len
    peak = raw.get("peak", False)
    if not isinstance(peak, bool):
        raise HookError(f"{where}: 'peak' must be a boolean")
    return CueSpec(offset=offset, duration=duration, text=text, peak=peak)


def _block_from_dict(raw: object, where: str) -> SpeechBlock:
    if not isinstance(raw, dict):
        raise HookError(f"{where} must be an object")
    start = _number(raw, "start", where)
    end = _number(raw, "end", where)
    if end <= start:
        raise HookError(f"{where}: end must be after start")
    length = end - start
    raw_cues = raw.get("cues")
    if raw_cues is None:
        cues = (_cue_from_dict({"text": _text(raw, "text", where)}, where, length),)
    elif isinstance(raw_cues, list) and raw_cues:
        cues = tuple(
            _cue_from_dict(c, f"{where}.cues[{i}]", length) for i, c in enumerate(raw_cues)
        )
    else:
        raise HookError(f"{where}: 'cues' must be a non-empty list")
    return SpeechBlock(start=start, end=end, cues=cues)


def blocks_from_dict(data: object) -> tuple[SpeechBlock, ...]:
    raw = data.get("blocks") if isinstance(data, dict) else data
    if not isinstance(raw, list) or not raw:
        raise HookError("hook blocks JSON needs a non-empty list")
    return tuple(_block_from_dict(item, f"blocks[{i}]") for i, item in enumerate(raw))


def hook_video_bounds(hook: Hook) -> tuple[tuple[float, float], ...]:
    """Each block's movie span, extended by the edit gap that follows it."""
    if not hook.blocks:
        raise HookError("hook has no speech blocks")
    bounds: list[tuple[float, float]] = []
    for index, block in enumerate(hook.blocks):
        duration = block.duration
        if index < len(hook.blocks) - 1:
            duration += hook.gap
        bounds.append((block.start, round(duration, 4)))
    total = sum(duration for _, duration in bounds)
    if abs(total - hook.duration) > 0.02:
        raise HookError(f"video spans total {total:.3f}s, audio hook is {hook.duration:.3f}s")
    return tuple(bounds)


def hook_video_spans(hook: Hook, fps: int) -> tuple[tuple[float, float, int], ...]:
    """Frame-exact spans whose rounded frame counts sum to the hook length."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    bounds = hook_video_bounds(hook)
    edges = [0]
    cursor = 0.0
    for _, duration in bounds:
        cursor += duration
        edges.append(round(cursor * fps))
    spans: list[tuple[float, float, int]] = []
    for index, (start, duration) in enumerate(bounds):
        frames = edges[index + 1] - edges[index]
        if frames < 1:
            raise HookError(f"hook span {index} rounds to zero frames")
        spans.append((start, duration, frames))
    return tuple(spans)


def _ass_time(seconds: float) -> str:
    total = max(0, round(seconds * 100))
    hours, rem = divmod(total, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, centis = divmod(rem, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _ass_text(text: str) -> str:
    """ASS treats braces as override tags and backslashes as escapes."""
    cleaned = text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")
    return cleaned.replace("\n", "\\N").strip()


def ass_document(hook: Hook) -> str:
    """Serif glow captions; peak cues scale up as the second rule lands."""
    head = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1080\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
        "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        "Style: Hook,Noto Serif,56,&H00FFFFFF,&H00FFFFFF,&H00101010,"
        "&H90000000,0,0,0,0,100,100,1,0,1,3,2,2,70,70,150,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n"
    )
    peaks = tuple(spec.peak for block in hook.blocks for spec in block.cues)
    lines: list[str] = []
    for cue, peak in zip(hook.cues, peaks):
        override = "{\\fs62\\b1\\blur8}" if peak else "{\\blur5}"
        lines.append(
            f"Dialogue: 0,{_ass_time(cue.start)},{_ass_time(cue.end)},Hook,,0,0,0,,"
            f"{override}{_ass_text(cue.text)}\n"
        )
    return head + "".join(lines)


def write_ass_atomic(path: Path, hook: Hook) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(ass_document(hook))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
