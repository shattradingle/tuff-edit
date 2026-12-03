"""Candidate ranking for body cuts: energy, close-up size, uniqueness."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from tuff_edit.models import (
    BuildError,
    Candidate,
    Recipe,
    SelectThresholds,
    SourceIndex,
    thresholds_for,
)
from tuff_edit.signals import signature_similarity

MIN_MOVIE_GAP = 75.0
SIMILARITY_MAX = 0.90
HOOK_EXCLUDE = (2560.0, 2665.0)


def _filter_pool(candidates: Sequence[Candidate], thresholds: SelectThresholds) -> list[Candidate]:
    return [
        c
        for c in candidates
        if c.face_frac >= thresholds.min_face_frac and c.face_area >= thresholds.min_face_area
    ]


def _relaxed_pool(
    candidates: Sequence[Candidate], thresholds: SelectThresholds, needed: int
) -> tuple[list[Candidate], SelectThresholds]:
    """Step down only when the strict close-up gate cannot cover every shot."""
    pool = _filter_pool(candidates, thresholds)
    active = thresholds
    while len(pool) < needed and active.min_face_frac > 0.15:
        active = SelectThresholds(
            min_face_frac=max(0.15, active.min_face_frac * 0.75),
            min_face_area=max(0.0005, active.min_face_area * 0.5),
        )
        logging.warning(
            "relaxing face gate to frac>=%.2f area>=%.4f to cover %d shots",
            active.min_face_frac,
            active.min_face_area,
            needed,
        )
        pool = _filter_pool(candidates, active)
    return pool, active


def _excluded(start: float, ranges: Sequence[tuple[float, float]]) -> bool:
    return any(lo <= start <= hi for lo, hi in ranges)


def _option_ok(
    cand: Candidate,
    need: float,
    chosen: Sequence[Candidate],
    min_gap: float,
    similarity_max: float,
    exclude: Sequence[tuple[float, float]],
) -> bool:
    if cand.max_len < need + 0.08 or _excluded(cand.start, exclude):
        return False
    if any(abs(cand.start - other.start) < min_gap for other in chosen):
        return False
    return not any(
        signature_similarity(cand.signature, other.signature) > similarity_max
        for other in chosen
        if cand.signature and other.signature
    )


def _style_weight(cand: Candidate, elapsed: float, need: float, majors: Sequence[float]) -> float:
    if any(abs(elapsed - major) <= 0.18 for major in majors) or need <= 0.45:
        return cand.motion * cand.face_area + 0.10 * cand.key_weight
    return cand.face_area + 0.10 * cand.motion


def _rank(
    cand: Candidate,
    elapsed: float,
    need: float,
    prev: Candidate,
    majors: Sequence[float],
) -> float:
    return (
        cand.score
        + 0.30 * abs(cand.luminance - prev.luminance)
        + 0.15 * cand.key_weight
        + 2.0 * _style_weight(cand, elapsed, need, majors)
    )


def select_candidates(
    recipe: Recipe,
    index: SourceIndex,
    *,
    thresholds: SelectThresholds | None = None,
    min_gap: float = MIN_MOVIE_GAP,
    similarity_max: float = SIMILARITY_MAX,
    exclude: Sequence[tuple[float, float]] = (),
    majors: Sequence[float] = (),
) -> list[Candidate]:
    """Pick unique face-forward shots, ranked by the energy each cut needs."""
    needs = [shot.duration for shot in recipe.shots]
    gate = thresholds or thresholds_for("live")
    pool, _ = _relaxed_pool(index.candidates, gate, len(needs))
    if not pool:
        raise BuildError("source index has no face-forward high-energy shots")
    chosen: list[Candidate] = []
    elapsed = 0.0
    for i, need in enumerate(needs):
        options = [
            cand
            for cand in pool
            if _option_ok(cand, need, chosen, min_gap, similarity_max, exclude)
        ]
        if not options:
            raise BuildError(
                f"no unique >= {min_gap:.0f}s-separated shot for cut {i} ({need:.2f}s)"
            )
        if not chosen:
            best = max(
                options,
                key=lambda c: c.score + 2.0 * _style_weight(c, elapsed, need, majors),
            )
        else:
            best = max(options, key=lambda c: _rank(c, elapsed, need, chosen[-1], majors))
        chosen.append(best)
        elapsed += need
    return chosen
