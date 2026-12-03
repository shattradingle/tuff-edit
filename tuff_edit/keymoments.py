"""Strict boundary for the optional curated high-energy scene catalogue."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class KeyMomentError(RuntimeError):
    """The key-moment catalogue is missing or malformed."""


@dataclass(frozen=True)
class KeyMoment:
    name: str
    start: float
    end: float
    weight: float
    tags: tuple[str, ...]

    @property
    def duration(self) -> float:
        return self.end - self.start


def _number(mapping: dict[str, Any], key: str, where: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KeyMomentError(f"{where}: '{key}' must be a number")
    return float(value)


def _text(mapping: dict[str, Any], key: str, where: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise KeyMomentError(f"{where}: '{key}' must be non-empty text")
    return value.strip()


def moment_from_dict(raw: object, where: str) -> KeyMoment:
    if not isinstance(raw, dict):
        raise KeyMomentError(f"{where} must be an object")
    tags_raw = raw.get("tags", [])
    if not isinstance(tags_raw, list) or any(not isinstance(t, str) for t in tags_raw):
        raise KeyMomentError(f"{where}: 'tags' must be a string list")
    moment = KeyMoment(
        name=_text(raw, "name", where),
        start=_number(raw, "start", where),
        end=_number(raw, "end", where),
        weight=_number(raw, "weight", where),
        tags=tuple(tags_raw),
    )
    if moment.duration <= 0:
        raise KeyMomentError(f"{where}: end must be after start")
    if moment.weight <= 0:
        raise KeyMomentError(f"{where}: weight must be positive")
    return moment


def moments_from_dict(data: object) -> tuple[KeyMoment, ...]:
    if not isinstance(data, dict):
        raise KeyMomentError("catalogue root must be an object")
    raw = data.get("moments")
    if not isinstance(raw, list) or not raw:
        raise KeyMomentError("catalogue needs a non-empty 'moments' list")
    return tuple(moment_from_dict(item, f"moments[{i}]") for i, item in enumerate(raw))


def load_moments(path: Path) -> tuple[KeyMoment, ...]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KeyMomentError(f"cannot read catalogue {path}: {exc}") from exc
    return moments_from_dict(raw)
