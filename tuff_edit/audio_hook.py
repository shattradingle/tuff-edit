"""WAV boundary, channel-aware voice pan and synthesised riser/impact helpers."""

from __future__ import annotations

import os
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 48000


class HookError(RuntimeError):
    """The hook audio could not be built or is not speech-free."""


def voice_pan_filter(channels: int) -> str:
    """Downmix to mono without tripping swr on stereo or 5.1 source layouts."""
    if channels >= 6:
        # Centre-weighted 5.1 keeps dialogue above room tone.
        return "pan=mono|c0=0.9*c2+0.15*c0+0.15*c1,highpass=f=85"
    if channels == 2:
        return "pan=mono|c0=0.5*c0+0.5*c1,highpass=f=85"
    return "anull"


def read_wav_mono(path: Path) -> np.ndarray:
    try:
        with wave.open(str(path), "rb") as handle:
            frames = handle.getnframes()
            raw = handle.readframes(frames)
    except (OSError, EOFError, wave.Error) as exc:
        raise HookError(f"cannot read wav {path}: {exc}") from exc
    if frames == 0 or len(raw) < 128:
        raise HookError(f"wav is empty: {path}")
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def write_wav_atomic(path: Path, signal: np.ndarray, sr: int = SR) -> None:
    if signal.ndim != 1 or len(signal) == 0:
        raise HookError("refusing to write empty audio")
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            with wave.open(handle, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sr)
                wav.writeframes(pcm)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def ensure_instrumental(text: str, min_chars: int = 3) -> None:
    """Guard the beat drop: any recognised word means foreign dialogue leaked in."""
    cleaned = "".join(ch for ch in text if ch.isalnum() or ch.isspace()).strip()
    if len(cleaned) >= min_chars:
        raise HookError(f"drop audio contains speech: {text[:120]!r}")


def normalize_peak(signal: np.ndarray, peak: float = 0.9) -> np.ndarray:
    if len(signal) == 0:
        raise HookError("cannot normalise empty audio")
    if not 0.0 < peak <= 1.0:
        raise ValueError(f"peak outside (0,1]: {peak}")
    top = float(np.max(np.abs(signal)))
    if top < 1e-6:
        raise HookError("audio is silent")
    return (signal * (peak / top)).astype(np.float32)


def _spectral_gate(signal: np.ndarray, low: float, high: float, sr: int) -> np.ndarray:
    spec = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), 1.0 / sr)
    spec[(freqs < low) | (freqs > high)] = 0.0
    return np.fft.irfft(spec, n=len(signal)).astype(np.float32)


def riser(duration: float, sr: int = SR, peak: float = 0.14, seed: int = 7) -> np.ndarray:
    """Sub-bass sweep plus filtered noise that crescendos into the drop."""
    if duration <= 0.05:
        raise ValueError(f"riser too short: {duration}")
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t = np.arange(n) / sr
    progress = t / duration
    freq = 26.0 + 70.0 * progress**2
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    tone = np.sin(phase)
    noise = _spectral_gate(rng.standard_normal(n).astype(np.float32), 40.0, 220.0, sr)
    noise /= float(np.max(np.abs(noise))) + 1e-6
    env = progress**1.7
    out = (0.82 * tone + 0.28 * noise) * env
    fade = min(int(0.012 * sr), n // 4)
    out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return normalize_peak(out.astype(np.float32), peak)


def impact(sr: int = SR, peak: float = 0.85, seed: int = 11) -> np.ndarray:
    """Breath-noise transient over a short sub thump for the cut into the beat."""
    rng = np.random.default_rng(seed)
    n = int(0.24 * sr)
    t = np.arange(n) / sr
    breath = _spectral_gate(rng.standard_normal(n).astype(np.float32), 700.0, 3200.0, sr)
    breath /= float(np.max(np.abs(breath))) + 1e-6
    breath *= np.exp(-t / 0.045).astype(np.float32)
    thump = np.sin(2.0 * np.pi * 54.0 * t) * np.exp(-t / 0.16)
    out = 0.55 * breath + 0.9 * thump
    return normalize_peak(out.astype(np.float32), peak)


def mix_intro(
    voice: np.ndarray, sr: int = SR, riser_peak: float = 0.13, peak: float = 0.96
) -> np.ndarray:
    """Duck a synth bed under the line and end on a hit that lands in the drop."""
    if len(voice) < int(0.5 * sr):
        raise HookError("intro speech is too short")
    out = normalize_peak(voice.astype(np.float32), 0.88)
    bed = riser(len(out) / sr, sr=sr, peak=riser_peak)
    out[: len(bed)] += bed
    hit = impact(sr=sr, peak=0.8)
    out[-len(hit) :] += hit
    return normalize_peak(out, peak)


def concat_audio(parts: list[np.ndarray]) -> np.ndarray:
    if not parts:
        raise HookError("no audio parts to concatenate")
    if any(len(part) == 0 for part in parts):
        raise HookError("empty audio part")
    return np.concatenate(parts).astype(np.float32)
