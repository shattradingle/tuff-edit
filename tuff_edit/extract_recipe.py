"""Extract the reference edit's cut grid, audio, onsets and per-shot stats."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from tuff_edit.media import (
    clean_cuts,
    decode_audio,
    decode_gray,
    extract_audio,
    ffprobe,
    scene_cuts,
    write_json_atomic,
)
from tuff_edit.models import Drop, Recipe, RecipeStats, Shot, recipe_to_dict
from tuff_edit.signals import (
    bass_drops,
    flash_times,
    onset_peaks,
    video_metrics,
    window_features,
)


def shot_stats(
    frames: np.ndarray, fps: float, cuts: tuple[float, ...], duration: float
) -> tuple[Shot, ...]:
    bounds = (0.0, *cuts, duration)
    shots: list[Shot] = []
    for index, (start, end) in enumerate(itertools.pairwise(bounds)):
        lo = max(0, round(start * fps))
        hi = min(len(frames), max(lo + 2, round(end * fps)))
        chunk = frames[lo:hi]
        if len(chunk) < 2:
            raise ValueError(f"shot {index} has too few frames ({len(chunk)})")
        feat = window_features(chunk, static_below=0.015)
        shots.append(
            Shot(
                index=index,
                start=round(start, 3),
                end=round(end, 3),
                motion=round(feat["motion"], 5),
                luminance=round(feat["luminance"], 4),
                contrast=round(feat["contrast"], 4),
            )
        )
    return tuple(shots)


def build_recipe(ref: Path, audio_out: Path) -> Recipe:
    probe = ffprobe(ref)
    if not probe.has_audio:
        raise ValueError(f"reference has no audio: {ref}")
    fps = min(30.0, probe.fps)
    cuts = tuple(round(c, 3) for c in clean_cuts(scene_cuts(ref)))
    if len(cuts) < 2:
        raise ValueError(f"reference yielded {len(cuts)} cuts; need at least 2")
    frames = decode_gray(ref, 0.0, probe.duration, fps=fps)
    metrics = video_metrics(frames, fps, cuts)
    flashes = flash_times(frames, fps, cuts)
    signal = decode_audio(ref)
    onsets, _strengths = onset_peaks(signal, 16000)
    drop_times, drop_strength = bass_drops(signal, 16000)
    extract_audio(ref, audio_out)
    return Recipe(
        name=ref.stem,
        source=str(ref),
        audio=str(audio_out.resolve()),
        duration=round(probe.duration, 3),
        fps=round(probe.fps, 3),
        width=probe.width,
        height=probe.height,
        cuts=cuts,
        onsets=onsets,
        drops=tuple(Drop(t, s) for t, s in zip(drop_times, drop_strength, strict=True)),
        flash_times=flashes,
        shots=shot_stats(frames, fps, cuts, probe.duration),
        stats=RecipeStats(
            ramp_ratio=round(metrics.ramp_ratio, 2),
            slow_pct=round(metrics.slow_pct, 1),
            flashes=len(flashes),
            mean_lum=round(metrics.mean_lum, 4),
        ),
    )


def write_recipe(recipe: Recipe, out: Path) -> None:
    write_json_atomic(out, recipe_to_dict(recipe))
