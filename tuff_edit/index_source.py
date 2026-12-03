"""Face-aware source index: sample scenes, keep shots with real subjects."""

from __future__ import annotations

import logging
import random
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from tuff_edit.keymoments import KeyMoment, load_moments
from tuff_edit.media import decode_bgr, decode_gray, ffprobe
from tuff_edit.models import (
    Candidate,
    MediaError,
    SelectThresholds,
    SourceIndex,
    SourceIndexError,
    thresholds_for,
)
from tuff_edit.signals import frame_signature, window_features
from tuff_edit.subject import Subject, SubjectError, detect_subject, load_detector

SCAN_FPS = 6.0
SCAN_SECONDS = 0.55
SCAN_MAX_LEN = 2.6


@dataclass(frozen=True)
class Scan:
    time: float
    motion: float
    luminance: float
    contrast: float
    black_frac: float
    static_pct: float
    max_diff: float
    max_len: float
    subject_x: float
    face_frac: float
    face_area: float
    key_weight: float
    signature: tuple[float, ...]

    def as_features(self) -> dict[str, float]:
        return {
            "motion": self.motion,
            "luminance": self.luminance,
            "contrast": self.contrast,
            "black_frac": self.black_frac,
            "static_pct": self.static_pct,
            "max_diff": self.max_diff,
            "face_frac": self.face_frac,
            "face_area": self.face_area,
            "key_weight": self.key_weight,
        }


_local = threading.local()


def detector_for(profile: str):
    """Thread-local YuNet detector; anime degrades to None instead of failing."""
    cached = getattr(_local, "detector", None)
    if cached is not None:
        return cached
    try:
        detector = load_detector()
    except SubjectError:
        if profile != "anime":
            raise
        logging.warning("YuNet model unavailable; using anime saliency fallback")
        detector = None
    _local.detector = detector
    return detector


def score_candidate(f: dict[str, float]) -> float:
    """High-energy, face-forward shots; the face-area reward is deliberately uncapped."""
    return (
        f["contrast"] * 2.6
        + min(f["motion"], 0.14) * 7.0
        + f["face_frac"] * 1.35
        + f["face_area"] * 10.0
        + f["key_weight"] * 0.55
        - max(0.0, 0.02 - f["luminance"]) * 6.0
        - max(0.0, f["luminance"] - 0.88) * 4.0
        - f["black_frac"] * 6.0
        - (f["static_pct"] / 100.0) * 1.2
    )


def acceptable(f: dict[str, float], thresholds: SelectThresholds | None = None) -> bool:
    """Reject background plates even when they are contrasty and moving."""
    gate = thresholds or thresholds_for("live")
    dark_key_moment = (
        f["key_weight"] >= 2.0 and f["contrast"] >= 0.004 and f["face_area"] >= gate.min_face_area
    )
    return (
        0.02 <= f["luminance"] <= 0.90
        and (f["contrast"] >= 0.010 or dark_key_moment)
        and f["black_frac"] <= 0.30
        and f["static_pct"] <= 75.0
        and f["motion"] >= 0.0015
        and f["max_diff"] <= 0.60
        and f["face_frac"] >= gate.min_face_frac
        and f["face_area"] >= gate.min_face_area
    )


def _features(gray) -> dict[str, float]:
    # Short windows genuinely look static; the face gate is the subject signal.
    return window_features(gray)


def scan_window(
    src: Path,
    time: float,
    length: float,
    key_weight: float,
    detector,
    profile: str,
) -> Scan | None:
    try:
        gray = decode_gray(src, time, length, fps=SCAN_FPS, timeout=30)
        bgr = decode_bgr(src, time, length, fps=SCAN_FPS, timeout=30)
    except MediaError:
        return None
    feat = _features(gray)
    subject: Subject = detect_subject(bgr, detector, profile=profile)
    signature = frame_signature(bgr[len(bgr) // 2].mean(axis=2) / 255.0)
    return Scan(
        time=time,
        motion=feat["motion"],
        luminance=feat["luminance"],
        contrast=feat["contrast"],
        black_frac=feat["black_frac"],
        static_pct=feat["static_pct"],
        max_diff=feat["max_diff"],
        max_len=SCAN_MAX_LEN,
        subject_x=subject.x,
        face_frac=subject.face_frac,
        face_area=subject.face_area,
        key_weight=key_weight,
        signature=signature,
    )


def _grid_times(start: float, end: float, count: int) -> list[float]:
    if count <= 0:
        return []
    rng = random.Random(7)
    span = end - start
    step = span / count
    return [
        round(start + (i + 0.5) * step + rng.uniform(-0.3, 0.3) * step, 3) for i in range(count)
    ]


def seed_times(
    moments: Sequence[KeyMoment], body_start: float, body_end: float, samples: int
) -> list[tuple[float, float]]:
    """Curated moments plus a uniform grid; empty moments still produce anchors."""
    seeds: list[tuple[float, float]] = []
    for moment in moments:
        start = max(body_start, moment.start)
        end = min(body_end, moment.end) - SCAN_SECONDS
        t = start
        while t <= end:
            seeds.append((round(t, 3), moment.weight))
            t += 1.5
    seeds.extend((t, 0.35) for t in _grid_times(body_start, body_end, samples))
    best: dict[float, float] = {}
    for time, weight in seeds:
        best[time] = max(best.get(time, 0.0), weight)
    return sorted(best.items())


def _parallel(pool: ThreadPoolExecutor, src: Path, seeds, profile: str) -> list[Scan]:
    detector = detector_for(profile)
    futures = [
        pool.submit(scan_window, src, t, SCAN_SECONDS, w, detector, profile) for t, w in seeds
    ]
    out: list[Scan] = []
    for future in futures:
        scan = future.result()
        if scan is not None:
            out.append(scan)
    if not out:
        raise SourceIndexError("every source scan failed")
    return out


def diverse(cands: Sequence[Scan], count: int, min_gap: float) -> list[Scan]:
    chosen: list[Scan] = []
    for cand in sorted(cands, key=lambda c: score_candidate(c.as_features()), reverse=True):
        if all(abs(cand.time - other.time) >= min_gap for other in chosen):
            chosen.append(cand)
            if len(chosen) >= count:
                break
    return chosen


def build_index(
    src: Path,
    count: int,
    samples: int,
    workers: int,
    *,
    moments_path: Path | None = None,
    lead: float = 180.0,
    tail: float = 480.0,
    profile: str = "live",
    thresholds: SelectThresholds | None = None,
) -> SourceIndex:
    """Scan the film body; lead/tail skip head credits and the end crawl."""
    probe = ffprobe(src)
    body_start = min(lead, probe.duration * 0.05)
    body_end = probe.duration - tail
    if body_end - body_start < 900.0:
        raise SourceIndexError("movie is too short after skipping head/tail")
    moments = load_moments(moments_path) if moments_path is not None else ()
    gate = thresholds or thresholds_for(profile)
    seeds = seed_times(moments, body_start, body_end, samples)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scans = _parallel(pool, src, seeds, profile)
    good = [s for s in scans if acceptable(s.as_features(), gate)]
    if len(good) < min(count, 20):
        raise SourceIndexError(
            f"only {len(good)} face-bearing high-energy shots found; "
            "widen the key-moment catalogue or raise --samples"
        )
    chosen = diverse(good, count, 0.8)
    candidates = tuple(
        Candidate(
            start=round(s.time, 3),
            max_len=round(s.max_len, 2),
            motion=round(s.motion, 5),
            luminance=round(s.luminance, 4),
            contrast=round(s.contrast, 4),
            score=round(score_candidate(s.as_features()), 4),
            subject_x=round(s.subject_x, 4),
            face_frac=round(s.face_frac, 4),
            face_area=round(s.face_area, 5),
            key_weight=round(s.key_weight, 2),
            signature=s.signature,
        )
        for s in chosen
    )
    return SourceIndex(str(src), round(body_start, 1), round(body_end, 1), candidates)
