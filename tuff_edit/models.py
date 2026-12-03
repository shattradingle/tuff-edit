"""Core typed records and strict JSON boundaries for recipes and source indexes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class TuffError(RuntimeError):
    """Base error for the edit pipeline."""


class MediaError(TuffError):
    """ffmpeg/ffprobe failed or returned unusable media."""


class RecipeError(TuffError):
    """Reference recipe is missing or malformed."""


class SourceIndexError(TuffError):
    """Source index is missing or has no usable shots."""


class BuildError(TuffError):
    """The edit could not be assembled."""


@dataclass(frozen=True)
class Probe:
    duration: float
    fps: float
    width: int
    height: int
    bitrate_kbps: int
    has_audio: bool
    nb_frames: int | None
    audio_channels: int = 0


@dataclass(frozen=True)
class Shot:
    index: int
    start: float
    end: float
    motion: float
    luminance: float
    contrast: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Drop:
    time: float
    strength: float


@dataclass(frozen=True)
class RecipeStats:
    ramp_ratio: float
    slow_pct: float
    flashes: int
    mean_lum: float


@dataclass(frozen=True)
class Recipe:
    name: str
    source: str
    audio: str
    duration: float
    fps: float
    width: int
    height: int
    cuts: tuple[float, ...]
    onsets: tuple[float, ...]
    drops: tuple[Drop, ...]
    flash_times: tuple[float, ...]
    shots: tuple[Shot, ...]
    stats: RecipeStats


@dataclass(frozen=True)
class Candidate:
    start: float
    max_len: float
    motion: float
    luminance: float
    contrast: float
    score: float
    subject_x: float = 0.5
    face_frac: float = 0.0
    face_area: float = 0.0
    key_weight: float = 0.0
    signature: tuple[float, ...] = ()


@dataclass(frozen=True)
class SourceIndex:
    source: str
    body_start: float
    body_end: float
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class SelectThresholds:
    """Subject-quality gates for candidate shots; profile-specific."""

    min_face_frac: float
    min_face_area: float


def thresholds_for(profile: str) -> SelectThresholds:
    if profile == "live":
        return SelectThresholds(min_face_frac=0.60, min_face_area=0.035)
    if profile == "anime":
        return SelectThresholds(min_face_frac=0.10, min_face_area=0.004)
    raise BuildError(f"unknown profile: {profile!r} (live|anime)")


def _require(
    mapping: dict[str, Any],
    key: str,
    typ: type,
    where: str,
    error_cls: type[TuffError] = RecipeError,
) -> Any:
    if key not in mapping:
        raise error_cls(f"{where}: missing '{key}'")
    value = mapping[key]
    if typ is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, typ) or isinstance(value, bool):
        raise error_cls(f"{where}: '{key}' must be {typ.__name__}")
    return value


def _num_list(mapping: dict[str, Any], key: str, where: str) -> tuple[float, ...]:
    values = _require(mapping, key, list, where)
    out: list[float] = []
    for i, raw in enumerate(values):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise RecipeError(f"{where}: {key}[{i}] is not a number")
        out.append(float(raw))
    return tuple(out)


def _opt_num_list(mapping: dict[str, Any], key: str, where: str) -> tuple[float, ...]:
    if key not in mapping:
        return ()
    values = mapping[key]
    if not isinstance(values, list):
        raise SourceIndexError(f"{where}: '{key}' must be a list")
    out: list[float] = []
    for i, raw in enumerate(values):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise SourceIndexError(f"{where}: {key}[{i}] is not a number")
        value = float(raw)
        if not 0.0 <= value <= 1.0:
            raise SourceIndexError(f"{where}: {key}[{i}] outside [0,1]")
        out.append(value)
    return tuple(out)


def recipe_from_dict(data: object) -> Recipe:
    if not isinstance(data, dict):
        raise RecipeError("recipe root must be an object")
    where = "recipe"
    shots_raw = _require(data, "shots", list, where)
    shots: list[Shot] = []
    for i, item in enumerate(shots_raw):
        if not isinstance(item, dict):
            raise RecipeError(f"shots[{i}] must be an object")
        shots.append(
            Shot(
                index=_require(item, "index", int, f"shots[{i}]"),
                start=_require(item, "start", float, f"shots[{i}]"),
                end=_require(item, "end", float, f"shots[{i}]"),
                motion=_require(item, "motion", float, f"shots[{i}]"),
                luminance=_require(item, "luminance", float, f"shots[{i}]"),
                contrast=_require(item, "contrast", float, f"shots[{i}]"),
            )
        )
    drops_raw = _require(data, "drops", list, where)
    drops = tuple(
        Drop(
            time=_require(d, "time", float, f"drops[{i}]"),
            strength=_require(d, "strength", float, f"drops[{i}]"),
        )
        for i, d in enumerate(drops_raw)
        if isinstance(d, dict)
    )
    if len(drops) != len(drops_raw):
        raise RecipeError("every drop must be an object")
    stats_raw = _require(data, "stats", dict, where)
    stats = RecipeStats(
        ramp_ratio=_require(stats_raw, "ramp_ratio", float, "stats"),
        slow_pct=_require(stats_raw, "slow_pct", float, "stats"),
        flashes=_require(stats_raw, "flashes", int, "stats"),
        mean_lum=_require(stats_raw, "mean_lum", float, "stats"),
    )
    recipe = Recipe(
        name=_require(data, "name", str, where),
        source=_require(data, "source", str, where),
        audio=_require(data, "audio", str, where),
        duration=_require(data, "duration", float, where),
        fps=_require(data, "fps", float, where),
        width=_require(data, "width", int, where),
        height=_require(data, "height", int, where),
        cuts=_num_list(data, "cuts", where),
        onsets=_num_list(data, "onsets", where),
        drops=drops,
        flash_times=_num_list(data, "flash_times", where),
        shots=tuple(shots),
        stats=stats,
    )
    _validate_recipe(recipe)
    return recipe


def _validate_recipe(recipe: Recipe) -> None:
    if recipe.duration <= 0 or recipe.fps <= 0:
        raise RecipeError("duration and fps must be positive")
    if len(recipe.cuts) < 2:
        raise RecipeError("need at least two cuts")
    if any(b <= a for a, b in zip(recipe.cuts, recipe.cuts[1:], strict=False)):
        raise RecipeError("cuts must be strictly increasing")
    if recipe.cuts[-1] >= recipe.duration:
        raise RecipeError("last cut must land before the reference ends")
    if any(s.end <= s.start for s in recipe.shots):
        raise RecipeError("shot boundaries must increase")


def recipe_to_dict(recipe: Recipe) -> dict[str, Any]:
    return {
        "name": recipe.name,
        "source": recipe.source,
        "audio": recipe.audio,
        "duration": recipe.duration,
        "fps": recipe.fps,
        "width": recipe.width,
        "height": recipe.height,
        "cuts": list(recipe.cuts),
        "onsets": list(recipe.onsets),
        "drops": [{"time": d.time, "strength": d.strength} for d in recipe.drops],
        "flash_times": list(recipe.flash_times),
        "shots": [
            {
                "index": s.index,
                "start": s.start,
                "end": s.end,
                "motion": s.motion,
                "luminance": s.luminance,
                "contrast": s.contrast,
            }
            for s in recipe.shots
        ],
        "stats": {
            "ramp_ratio": recipe.stats.ramp_ratio,
            "slow_pct": recipe.stats.slow_pct,
            "flashes": recipe.stats.flashes,
            "mean_lum": recipe.stats.mean_lum,
        },
    }


def candidate_to_dict(candidate: Candidate) -> dict[str, Any]:
    return {
        "start": candidate.start,
        "max_len": candidate.max_len,
        "motion": candidate.motion,
        "luminance": candidate.luminance,
        "contrast": candidate.contrast,
        "score": candidate.score,
        "subject_x": candidate.subject_x,
        "face_frac": candidate.face_frac,
        "face_area": candidate.face_area,
        "key_weight": candidate.key_weight,
        "signature": list(candidate.signature),
    }


def index_to_dict(index: SourceIndex) -> dict[str, Any]:
    return {
        "source": index.source,
        "body_start": index.body_start,
        "body_end": index.body_end,
        "candidates": [candidate_to_dict(c) for c in index.candidates],
    }


def index_from_dict(data: object) -> SourceIndex:
    if not isinstance(data, dict):
        raise SourceIndexError("source index root must be an object")
    where = "source_index"

    def req(mapping: dict[str, Any], key: str, typ: type, place: str) -> Any:
        return _require(mapping, key, typ, place, SourceIndexError)

    def req_opt(mapping: dict[str, Any], key: str, typ: type, default: float, place: str) -> float:
        if key not in mapping:
            return default
        return _require(mapping, key, typ, place, SourceIndexError)

    raw = req(data, "candidates", list, where)
    candidates: list[Candidate] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise SourceIndexError(f"candidates[{i}] must be an object")
        candidate = Candidate(
            start=req(item, "start", float, f"candidates[{i}]"),
            max_len=req(item, "max_len", float, f"candidates[{i}]"),
            motion=req(item, "motion", float, f"candidates[{i}]"),
            luminance=req(item, "luminance", float, f"candidates[{i}]"),
            contrast=req(item, "contrast", float, f"candidates[{i}]"),
            score=req(item, "score", float, f"candidates[{i}]"),
            subject_x=req_opt(item, "subject_x", float, 0.5, f"candidates[{i}]"),
            face_frac=req_opt(item, "face_frac", float, 0.0, f"candidates[{i}]"),
            face_area=req_opt(item, "face_area", float, 0.0, f"candidates[{i}]"),
            key_weight=req_opt(item, "key_weight", float, 0.0, f"candidates[{i}]"),
            signature=_opt_num_list(item, "signature", f"candidates[{i}]"),
        )
        if not 0.0 <= candidate.subject_x <= 1.0:
            raise SourceIndexError(f"candidates[{i}].subject_x outside [0,1]")
        if not 0.0 <= candidate.face_frac <= 1.0:
            raise SourceIndexError(f"candidates[{i}].face_frac outside [0,1]")
        if candidate.signature and len(candidate.signature) != 64:
            raise SourceIndexError(f"candidates[{i}].signature must have 64 cells")
        candidates.append(candidate)
    if not candidates:
        raise SourceIndexError("source index contains no candidates")
    return SourceIndex(
        source=req(data, "source", str, where),
        body_start=req(data, "body_start", float, where),
        body_end=req(data, "body_end", float, where),
        candidates=tuple(candidates),
    )
