"""Splice hook speech blocks into one aligned WAV with the riser bed."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from tuff_edit.audio_hook import mix_intro, read_wav_mono, voice_pan_filter, write_wav_atomic
from tuff_edit.hook import Hook, HookError, SpeechBlock
from tuff_edit.media import run

SAMPLE_RATE = 48000
HOOK_PEAK = 0.60
FADE_IN = 0.010
FADE_OUT = 0.015


def _span_cmd(source: Path, block: SpeechBlock, dest: Path, channels: int) -> list[str]:
    fade_out = max(0.0, block.duration - FADE_OUT)
    audio_filter = (
        f"{voice_pan_filter(channels)},afade=t=in:st=0:d={FADE_IN},"
        f"afade=t=out:st={fade_out:.3f}:d={FADE_OUT}"
    )
    return [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-ss",
        f"{block.start:.3f}",
        "-t",
        f"{block.duration:.3f}",
        "-i",
        str(source),
        "-vn",
        "-af",
        audio_filter,
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(dest),
    ]


def _exact(signal: np.ndarray, samples: int) -> np.ndarray:
    """AAC priming/seek can shorten a span; pad or trim so cues stay aligned."""
    if len(signal) >= samples:
        return signal[:samples].astype(np.float32)
    return np.pad(signal, (0, samples - len(signal))).astype(np.float32)


def hook_audio(
    source: Path,
    hook: Hook,
    dest: Path,
    channels: int = 2,
    timeout: float = 180,
) -> Path:
    """Extract each voiced block, bridge only the short gaps, add the riser."""
    if not source.is_file():
        raise HookError(f"hook source missing: {source}")
    if not hook.blocks:
        raise HookError("hook has no speech blocks")
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts: list[np.ndarray] = []
    silence = np.zeros(round(hook.gap * SAMPLE_RATE), dtype=np.float32)
    with tempfile.TemporaryDirectory(prefix="tuff_hook_", dir=dest.parent) as tmp:
        for index, block in enumerate(hook.blocks):
            path = Path(tmp) / f"span_{index}.wav"
            run(_span_cmd(source, block, path, channels), timeout=timeout)
            if not path.is_file() or path.stat().st_size < 2048:
                raise HookError(f"dialogue span {index} produced no audio")
            target = round(block.duration * SAMPLE_RATE)
            parts.append(_exact(read_wav_mono(path), target))
            if index < len(hook.blocks) - 1:
                parts.append(silence)
        voice = np.concatenate(parts).astype(np.float32)
        expected = round(hook.duration * SAMPLE_RATE)
        if abs(len(voice) - expected) > SAMPLE_RATE // 10:
            raise HookError(f"spliced audio is {len(voice)} samples, expected ~{expected}")
        write_wav_atomic(dest, mix_intro(voice, peak=HOOK_PEAK))
    return dest
