"""Pure signal and frame analysis: motion, luminance, audio onsets, and frame signatures."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

HOP = 160
WIN = 512


@dataclass(frozen=True)
class VideoMetrics:
    p50_mot: float
    p95_mot: float
    ramp_ratio: float
    slow_pct: float
    flashes: int
    mean_lum: float


@dataclass(frozen=True)
class BeatSync:
    med_err_ms: float
    pct_50ms: float
    pct_80ms: float


def diffs(frames: np.ndarray) -> np.ndarray:
    if len(frames) < 2:
        return np.zeros(0, dtype=np.float32)
    return np.mean(np.abs(frames[1:] - frames[:-1]), axis=(1, 2))


def lums(frames: np.ndarray) -> np.ndarray:
    if len(frames) == 0:
        return np.zeros(0, dtype=np.float32)
    return np.mean(frames, axis=(1, 2))


def contrast(frames: np.ndarray) -> float:
    if len(frames) == 0:
        return 0.0
    gray = frames.astype(np.float32)
    gx = np.abs(np.diff(gray, axis=2)).mean()
    gy = np.abs(np.diff(gray, axis=1)).mean()
    return float(0.5 * (gx + gy))


def cut_mask(count: int, fps: float, cuts: Sequence[float]) -> np.ndarray:
    mask = np.ones(count, dtype=bool)
    for cut in cuts:
        idx = round(cut * fps)
        mask[max(0, idx - 1) : min(count, idx + 2)] = False
    return mask


def video_metrics(frames: np.ndarray, fps: float, cuts: Sequence[float]) -> VideoMetrics:
    """Compute motion percentiles, speed-ramp ratio, slow-hold share, and flash count."""
    motion = diffs(frames)
    lum = lums(frames)
    lum_diff = np.abs(lum[1:] - lum[:-1])
    keep = cut_mask(len(motion), fps, cuts)
    kept_motion = motion[keep] if keep.any() else motion
    kept_lum = lum_diff[keep] if keep.any() else lum_diff
    p50 = float(np.percentile(kept_motion, 50)) if kept_motion.size else 0.0
    p95 = float(np.percentile(kept_motion, 95)) if kept_motion.size else 0.0
    return VideoMetrics(
        p50_mot=p50,
        p95_mot=p95,
        ramp_ratio=p95 / (p50 + 1e-5),
        slow_pct=float(np.mean(kept_motion < 0.015) * 100.0) if kept_motion.size else 0.0,
        flashes=int(np.sum(kept_lum > 0.10)) if kept_lum.size else 0,
        mean_lum=float(np.mean(lum)) if lum.size else 0.0,
    )


def flash_times(
    frames: np.ndarray, fps: float, cuts: Sequence[float], threshold: float = 0.10
) -> tuple[float, ...]:
    lum = lums(frames)
    if len(lum) < 2:
        return ()
    jumps = np.abs(lum[1:] - lum[:-1])
    keep = cut_mask(len(jumps), fps, cuts)
    hits = np.flatnonzero((jumps > threshold) & keep)
    return tuple(round(float((i + 1) / fps), 3) for i in hits)


def snap_cuts(
    cuts: Sequence[float], onsets: Sequence[float], max_shift: float = 0.045
) -> tuple[float, ...]:
    """Nudge cuts onto a nearby onset without breaking order or the rhythm."""
    if max_shift <= 0:
        raise ValueError("max_shift must be positive")
    if not onsets:
        return tuple(sorted(cuts))
    arr = np.asarray(onsets, dtype=np.float64)
    snapped: list[float] = []
    for cut in sorted(cuts):
        near = float(arr[int(np.argmin(np.abs(arr - cut)))])
        moved = near if abs(near - cut) <= max_shift else cut
        snapped.append(round(moved, 3))
    for prev, nxt in itertools.pairwise(snapped):
        if nxt - prev < 1e-3:
            raise ValueError("snapping collapsed two cuts together")
    return tuple(snapped)


def beat_sync(cuts: Sequence[float], onsets: Sequence[float]) -> BeatSync:
    if not cuts or not onsets:
        return BeatSync(-1.0, 0.0, 0.0)
    arr = np.asarray(onsets, dtype=np.float64)
    errs = np.array([float(np.min(np.abs(arr - c)) * 1000.0) for c in cuts])
    return BeatSync(
        med_err_ms=float(np.median(errs)),
        pct_50ms=float(np.mean(errs <= 50.0) * 100.0),
        pct_80ms=float(np.mean(errs <= 80.0) * 100.0),
    )


def _spectra(signal: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    if len(signal) < WIN:
        return np.zeros((0, WIN // 2 + 1)), np.zeros(0)
    frames = np.lib.stride_tricks.sliding_window_view(signal, WIN)[::HOP]
    windowed = frames * np.hanning(WIN)
    spec = np.abs(np.fft.rfft(windowed, axis=1))
    freqs = np.fft.rfftfreq(WIN, 1.0 / sr)
    bass = spec[:, (freqs >= 20) & (freqs <= 180)].sum(axis=1)
    return spec, bass


def _pick_peaks(env: np.ndarray, min_gap: int, threshold: float, look: int = 15) -> list[int]:
    peaks: list[int] = []
    for i in range(5, len(env) - 2):
        local = float(np.mean(env[max(0, i - look) : min(len(env), i + look)]))
        if (
            env[i] > local * 1.65
            and env[i] > threshold
            and env[i] >= env[i - 1]
            and env[i] >= env[i + 1]
            and (not peaks or (i - peaks[-1]) >= min_gap)
        ):
            peaks.append(i)
    return peaks


def onset_peaks(signal: np.ndarray, sr: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    spec, bass = _spectra(signal, sr)
    if len(spec) < 6:
        return (), ()
    flux = np.concatenate([[0.0], np.maximum(0.0, np.diff(spec, axis=0)).sum(axis=1)])
    bass_rise = np.concatenate([[0.0], np.maximum(0.0, np.diff(bass))])
    flux_n = flux / (np.median(flux) + 1e-6)
    bass_n = bass_rise / (np.median(bass_rise) + 1e-6)
    env = 0.6 * flux_n + 0.4 * bass_n
    idx = _pick_peaks(env, max(1, int(0.12 * sr / HOP)), 2.2)
    times = tuple(round(i * HOP / sr, 3) for i in idx)
    strengths = tuple(round(float(env[i]), 3) for i in idx)
    return times, strengths


def bass_drops(
    signal: np.ndarray, sr: int, limit: int = 6
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    spec, bass = _spectra(signal, sr)
    if len(spec) < 6:
        return (), ()
    rise = np.concatenate([[0.0], np.maximum(0.0, np.diff(bass))])
    rise_n = rise / (np.median(rise) + 1e-6)
    idx = _pick_peaks(rise_n, max(1, int(0.20 * sr / HOP)), 1.8)
    ranked = sorted(idx, key=lambda i: float(rise_n[i]), reverse=True)[:limit]
    chosen: list[int] = []
    for i in sorted(ranked):
        if not chosen or (i - chosen[-1]) >= max(1, int(0.20 * sr / HOP)):
            chosen.append(i)
    return tuple(round(i * HOP / sr, 3) for i in chosen), tuple(
        round(float(rise_n[i]), 3) for i in chosen
    )


def frame_signature(gray: np.ndarray, grid: int = 8) -> tuple[float, ...]:
    """Block-mean thumbnail used to reject visually near-duplicate shots.

    Pure numpy keeps this usable from the indexer and from verification;
    two different dark hallways still differ in their coarse light layout.
    """
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError("frame_signature needs a 2-D non-empty frame")
    if grid < 2 or gray.shape[0] < grid or gray.shape[1] < grid:
        raise ValueError(f"frame {gray.shape} is too small for a {grid}x{grid} grid")
    ys = np.linspace(0, gray.shape[0], grid + 1).astype(int)
    xs = np.linspace(0, gray.shape[1], grid + 1).astype(int)
    cells = (
        float(gray[ys[i] : ys[i + 1], xs[j] : xs[j + 1]].mean())
        for i in range(grid)
        for j in range(grid)
    )
    return tuple(round(value, 4) for value in cells)


def signature_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Normalised 1 - L2 distance in [0, 1]; 1.0 means identical layout."""
    if len(a) != len(b) or not a:
        raise ValueError("signature vectors must be non-empty and equal length")
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    scale = float(np.linalg.norm(va) + np.linalg.norm(vb)) + 1e-6
    return float(max(0.0, 1.0 - float(np.linalg.norm(va - vb)) / scale))


def window_features(frames: np.ndarray, static_below: float = 0.004) -> dict[str, float]:
    """Coarse candidate features: motion, exposure, edges, dead/slow frames."""
    if len(frames) < 2:
        raise ValueError("need at least two frames")
    d = diffs(frames)
    lum = lums(frames)
    return {
        "motion": float(np.mean(d)),
        "max_diff": float(np.max(d)),
        "luminance": float(np.mean(lum)),
        "contrast": contrast(frames),
        "black_frac": float(np.mean(lum < 0.03)),
        "static_pct": float(np.mean(d < static_below) * 100.0),
    }
