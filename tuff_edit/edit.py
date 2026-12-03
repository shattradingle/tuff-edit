"""Pure edit planning, candidate ranking, speed ramps and ffmpeg filter strings."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from dataclasses import dataclass

from tuff_edit.hook import Hook
from tuff_edit.manifest import RenderManifest, SegmentRecord
from tuff_edit.models import (
    BuildError,
    Drop,
    Recipe,
    SelectThresholds,
    SourceIndex,
    thresholds_for,
)
from tuff_edit.selection import select_candidates
from tuff_edit.subject import crop_offset, pan_crop_expr

FPS = 30
RAMP_START = 1.85
REQUIRED_MOVIE_GAP = 45.0
MINTERP = "minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"


@dataclass(frozen=True)
class Segment:
    index: int
    out_start: float
    frames: int
    source_start: float
    need: float
    face_frac: float
    face_area: float
    signature: tuple[float, ...]
    crop_size: int
    crop_x: int
    crop_expr: str
    punch: float
    shake: float


@dataclass(frozen=True)
class Plan:
    recipe: Recipe
    hook: Hook
    hook_len: float
    intro_crop_x: int
    crop_size: int
    segments: tuple[Segment, ...]
    majors: tuple[float, ...]
    final: float
    fps: int
    profile: str
    grade: str
    interp: str


def body_bounds(recipe: Recipe, hook_len: float, fps: int) -> list[float]:
    """Quantise every reference boundary to a frame after the intro."""
    raw = [0.0, *recipe.cuts, recipe.duration]
    bounds = [round(hook_len + round(t * fps) / fps, 6) for t in raw]
    for i in range(1, len(bounds)):
        if bounds[i] <= bounds[i - 1]:
            bounds[i] = bounds[i - 1] + 1.0 / fps
    return bounds


def top_drops(drops: Sequence[Drop], count: int = 4, min_gap: float = 0.30) -> tuple[float, ...]:
    """Strongest bass drops, thinned so flashes do not become a strobe."""
    chosen: list[float] = []
    for drop in sorted(drops, key=lambda d: d.strength, reverse=True):
        if all(abs(drop.time - other) >= min_gap for other in chosen):
            chosen.append(drop.time)
            if len(chosen) >= count:
                break
    return tuple(round(t, 3) for t in sorted(chosen))


def shot_style(body_start: float, frames: int, majors: Sequence[float]) -> tuple[float, float]:
    if any(abs(body_start - major) <= 0.18 for major in majors):
        return 0.13, 1.8
    return (0.075, 0.7) if frames <= 5 else (0.05, 0.5)


def grade_for_profile(profile: str) -> str:
    return "vivid" if profile == "anime" else "teal"


def rife_available() -> bool:
    return shutil.which("rife-ncnn-vulkan") is not None


def interp_filters(mode: str, profile: str) -> tuple[str, ...]:
    """Optical-flow smoothing filters; RIFE needs its binary on PATH."""
    if mode == "none":
        return ()
    if mode == "minterpolate":
        prefix = ("mpdecimate",) if profile == "anime" else ()
        return (*prefix, MINTERP)
    if mode == "rife":
        if not rife_available():
            raise BuildError(
                "--interp rife requested but rife-ncnn-vulkan is not on PATH; "
                "install it or use --interp minterpolate"
            )
        return (MINTERP,)
    raise BuildError(f"unknown interp mode {mode!r} (none|minterpolate|rife)")


def plan_segments(
    recipe: Recipe,
    index: SourceIndex,
    hook_len: float,
    frame_w: int,
    crop_size: int,
    fps: int,
    majors: Sequence[float],
    *,
    profile: str = "live",
    thresholds: SelectThresholds | None = None,
    exclude: Sequence[tuple[float, float]] = (),
) -> tuple[Segment, ...]:
    bounds = body_bounds(recipe, hook_len, fps)
    picks = select_candidates(recipe, index, thresholds=thresholds, exclude=exclude, majors=majors)
    segments: list[Segment] = []
    for i, (start, end, cand) in enumerate(zip(bounds[:-1], bounds[1:], picks, strict=True)):
        frames = round((end - start) * fps)
        if frames < 1:
            raise BuildError(f"body shot {i} rounds to zero frames")
        punch, shake = shot_style(start - hook_len, frames, majors)
        crop_x = crop_offset(cand.subject_x, frame_w, crop_size)
        segments.append(
            Segment(
                index=i,
                out_start=start,
                frames=frames,
                source_start=cand.start,
                need=end - start,
                face_frac=cand.face_frac,
                face_area=cand.face_area,
                signature=cand.signature,
                crop_size=crop_size,
                crop_x=crop_x,
                crop_expr=pan_crop_expr((cand.subject_x,), frame_w, crop_size, fps),
                punch=punch,
                shake=shake,
            )
        )
    return tuple(segments)


def build_plan(
    recipe: Recipe,
    index: SourceIndex,
    hook: Hook,
    hook_len: float,
    intro_crop_x: int,
    crop_size: int,
    frame_w: int,
    fps: int,
    *,
    profile: str = "live",
    grade: str | None = None,
    interp: str = "none",
    thresholds: SelectThresholds | None = None,
    exclude: Sequence[tuple[float, float]] = (),
) -> Plan:
    majors = (0.0, *top_drops(recipe.drops))
    gate = thresholds or thresholds_for(profile)
    segments = plan_segments(
        recipe,
        index,
        hook_len,
        frame_w,
        crop_size,
        fps,
        majors,
        profile=profile,
        thresholds=gate,
        exclude=exclude,
    )
    body_len = round(recipe.duration * fps) / fps
    return Plan(
        recipe=recipe,
        hook=hook,
        hook_len=hook_len,
        intro_crop_x=intro_crop_x,
        crop_size=crop_size,
        segments=segments,
        majors=majors,
        final=round(hook_len + body_len, 3),
        fps=fps,
        profile=profile,
        grade=grade or grade_for_profile(profile),
        interp=interp,
    )


def _ramp(src_len: float, start: float = RAMP_START) -> str:
    """Slow hold at the head, accelerating into a fast snap on the cut."""
    end = 2.0 - start
    quad = (end - start) / (2.0 * src_len)
    return f"({start:.3f}*(PTS-STARTPTS)+{quad:.6f}*(PTS-STARTPTS)*(PTS-STARTPTS)*TB)"


def _zoompan(seg: Segment, fps: int) -> str:
    frames = max(seg.frames, 1)
    decay = f"exp(-9*on/{frames})"
    return (
        f"zoompan=z='1+{seg.punch:.3f}*{decay}'"
        f":x='iw/2-(iw/zoom/2)+{seg.shake:.2f}*sin(on*0.9)*{decay}'"
        f":y='ih/2-(ih/zoom/2)+{seg.shake:.2f}*cos(on*0.7)*{decay}'"
        f":d=1:s=1080x1080:fps={fps}"
    )


def _crop(crop_size: int, expr: str) -> str:
    return f"crop={crop_size}:{crop_size}:{expr}:(ih-{crop_size})/2"


def segment_filter(seg: Segment, fps: int, interp: str = "none", profile: str = "live") -> str:
    parts = [
        *interp_filters(interp, profile),
        f"setpts='{_ramp(seg.frames / fps)}'",
        f"fps={fps}",
        _crop(seg.crop_size, seg.crop_expr),
        "scale=1080:1080:flags=lanczos",
        "setsar=1",
        _zoompan(seg, fps),
    ]
    return ",".join(parts)


def hook_filter(frames: int, crop_size: int, pan_expr: str, fps: int, interp: str = "none") -> str:
    zoom = (
        f"zoompan=z='1+0.10*on/{frames}'"
        ":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":d=1:s=1080x1080:fps={fps}"
    )
    return ",".join(
        [
            *interp_filters(interp, "live"),
            "setpts=PTS-STARTPTS",
            f"fps={fps}",
            _crop(crop_size, pan_expr),
            "scale=1080:1080:flags=lanczos",
            "setsar=1",
            zoom,
        ]
    )


def manifest_from_plan(plan: Plan) -> RenderManifest:
    return RenderManifest(
        hook_start=plan.hook.start,
        hook_end=plan.hook.end,
        hook_len=plan.hook_len,
        final=plan.final,
        fps=plan.fps,
        segments=tuple(
            SegmentRecord(
                index=seg.index,
                source_start=seg.source_start,
                frames=seg.frames,
                duration=round(seg.frames / plan.fps, 4),
                face_frac=seg.face_frac,
                signature=seg.signature,
                crop_x=seg.crop_x,
            )
            for seg in plan.segments
        ),
    )
