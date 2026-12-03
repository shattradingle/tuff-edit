"""Render-level measurements; intentionally identical to analyze_edits.py."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tuff_edit.media import clean_cuts, decode_audio, decode_gray, ffprobe, scene_cuts
from tuff_edit.signals import (
    BeatSync,
    VideoMetrics,
    beat_sync,
    flash_times,
    onset_peaks,
    video_metrics,
)


@dataclass(frozen=True)
class Analysis:
    path: str
    duration: float
    fps: float
    width: int
    height: int
    cuts: tuple[float, ...]
    detected_cuts: int
    cuts_per_s: float
    med_shot: float
    min_shot: float
    onsets: int
    sync: BeatSync
    metrics: VideoMetrics
    flashes: tuple[float, ...]


def analyze_video(path: Path, planned_cuts: Sequence[float] | None = None) -> Analysis:
    probe = ffprobe(path)
    fps = min(30.0, probe.fps)
    detected = tuple(clean_cuts(scene_cuts(path)))
    # Planned cuts are ground truth for our own render; detection is QA only.
    cuts = tuple(round(c, 3) for c in planned_cuts) if planned_cuts is not None else detected
    frames = decode_gray(path, 0.0, probe.duration, fps=fps)
    metrics = video_metrics(frames, fps, cuts)
    signal = decode_audio(path) if probe.has_audio else np.zeros(0, dtype=np.float32)
    onsets, _ = onset_peaks(signal, 16000)
    boundaries = (0.0, *cuts, probe.duration)
    shot_lens = np.diff(boundaries)
    return Analysis(
        path=str(path),
        duration=probe.duration,
        fps=probe.fps,
        width=probe.width,
        height=probe.height,
        cuts=cuts,
        detected_cuts=len(detected),
        cuts_per_s=len(cuts) / probe.duration if probe.duration else 0.0,
        med_shot=float(np.median(shot_lens)) if len(shot_lens) else probe.duration,
        min_shot=float(np.min(shot_lens)) if len(shot_lens) else probe.duration,
        onsets=len(onsets),
        sync=beat_sync(cuts, onsets),
        metrics=metrics,
        flashes=flash_times(frames, fps, cuts),
    )


def comparison_rows(ref: Analysis, out: Analysis) -> list[tuple[str, str, str]]:
    return [
        ("duration_s", f"{ref.duration:.2f}", f"{out.duration:.2f}"),
        ("fps", f"{ref.fps:.0f}", f"{out.fps:.0f}"),
        ("resolution", f"{ref.width}x{ref.height}", f"{out.width}x{out.height}"),
        ("cuts", str(len(ref.cuts)), str(len(out.cuts))),
        ("cuts_detected", str(ref.detected_cuts), str(out.detected_cuts)),
        ("cuts_per_s", f"{ref.cuts_per_s:.2f}", f"{out.cuts_per_s:.2f}"),
        ("med_shot_s", f"{ref.med_shot:.2f}", f"{out.med_shot:.2f}"),
        ("onsets", str(ref.onsets), str(out.onsets)),
        ("med_beat_err_ms", f"{ref.sync.med_err_ms:.1f}", f"{out.sync.med_err_ms:.1f}"),
        ("sync_50ms_pct", f"{ref.sync.pct_50ms:.1f}", f"{out.sync.pct_50ms:.1f}"),
        ("sync_80ms_pct", f"{ref.sync.pct_80ms:.1f}", f"{out.sync.pct_80ms:.1f}"),
        ("p50_mot", f"{ref.metrics.p50_mot:.4f}", f"{out.metrics.p50_mot:.4f}"),
        ("p95_mot", f"{ref.metrics.p95_mot:.4f}", f"{out.metrics.p95_mot:.4f}"),
        ("ramp_ratio", f"{ref.metrics.ramp_ratio:.2f}", f"{out.metrics.ramp_ratio:.2f}"),
        ("slow_pct", f"{ref.metrics.slow_pct:.1f}", f"{out.metrics.slow_pct:.1f}"),
        ("flashes", str(ref.metrics.flashes), str(out.metrics.flashes)),
        ("mean_lum", f"{ref.metrics.mean_lum:.3f}", f"{out.metrics.mean_lum:.3f}"),
    ]


def print_table(
    rows: list[tuple[str, str, str]],
    ref_label: str = "reference",
    out_label: str = "render",
) -> None:
    width = max(len(r[0]) for r in rows) + 2
    print(f"{'metric':<{width}}{ref_label:>12}{out_label:>12}")
    print("-" * (width + 24))
    for name, a, b in rows:
        print(f"{name:<{width}}{a:>12}{b:>12}")
