"""Typed render manifest boundary for verification (atomic JSON on disk)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import TuffError


class ManifestError(TuffError):
    """The render manifest is missing or malformed."""


@dataclass(frozen=True)
class SegmentRecord:
    index: int
    source_start: float
    frames: int
    duration: float
    face_frac: float
    signature: tuple[float, ...]
    crop_x: int


@dataclass(frozen=True)
class RenderManifest:
    hook_start: float
    hook_end: float
    hook_len: float
    final: float
    fps: int
    segments: tuple[SegmentRecord, ...]


def manifest_to_dict(manifest: RenderManifest) -> dict[str, Any]:
    return {
        "hook_start": manifest.hook_start,
        "hook_end": manifest.hook_end,
        "hook_len": manifest.hook_len,
        "final": manifest.final,
        "fps": manifest.fps,
        "segments": [
            {
                "index": seg.index,
                "source_start": seg.source_start,
                "frames": seg.frames,
                "duration": seg.duration,
                "face_frac": seg.face_frac,
                "signature": list(seg.signature),
                "crop_x": seg.crop_x,
            }
            for seg in manifest.segments
        ],
    }


def _number(mapping: dict[str, Any], key: str, where: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{where}: '{key}' must be a number")
    return float(value)


def _number_list(mapping: dict[str, Any], key: str, where: str) -> tuple[float, ...]:
    raw = mapping.get(key)
    if not isinstance(raw, list):
        raise ManifestError(f"{where}: '{key}' must be a list")
    out: list[float] = []
    for i, value in enumerate(raw):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ManifestError(f"{where}: {key}[{i}] must be a number")
        out.append(float(value))
    return tuple(out)


def manifest_from_dict(data: object) -> RenderManifest:
    if not isinstance(data, dict):
        raise ManifestError("manifest root must be an object")
    raw = data.get("segments")
    if not isinstance(raw, list) or not raw:
        raise ManifestError("manifest needs a non-empty 'segments' list")
    records: list[SegmentRecord] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ManifestError(f"segments[{i}] must be an object")
        signature = _number_list(item, "signature", f"segments[{i}]")
        if len(signature) != 64:
            raise ManifestError(f"segments[{i}].signature must have 64 cells")
        records.append(
            SegmentRecord(
                index=int(_number(item, "index", f"segments[{i}]")),
                source_start=_number(item, "source_start", f"segments[{i}]"),
                frames=int(_number(item, "frames", f"segments[{i}]")),
                duration=_number(item, "duration", f"segments[{i}]"),
                face_frac=_number(item, "face_frac", f"segments[{i}]"),
                signature=signature,
                crop_x=int(_number(item, "crop_x", f"segments[{i}]")),
            )
        )
    return RenderManifest(
        hook_start=_number(data, "hook_start", "manifest"),
        hook_end=_number(data, "hook_end", "manifest"),
        hook_len=_number(data, "hook_len", "manifest"),
        final=_number(data, "final", "manifest"),
        fps=int(_number(data, "fps", "manifest")),
        segments=tuple(records),
    )
