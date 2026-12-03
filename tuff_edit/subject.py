"""Subject detection, trajectory smoothing and ffmpeg crop placement."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import TuffError

MODEL_ENV = "TUFF_YUNET_MODEL"
MODEL_DEFAULT = Path.home() / ".cache" / "tuff-edit" / "face_detection_yunet_2023mar.onnx"
MIN_SCORE = 0.55


class SubjectError(TuffError):
    """The face detector or its model could not be used."""


@dataclass(frozen=True)
class FaceBox:
    """Normalised face box; coordinates are 0..1 of the detected frame."""

    x: float
    y: float
    width: float
    height: float
    score: float

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def mass(self) -> float:
        return self.score * float(np.sqrt(self.area))


@dataclass(frozen=True)
class Subject:
    x: float
    face_frac: float
    face_area: float
    faces: int


def model_path() -> Path:
    override = os.environ.get(MODEL_ENV)
    return Path(override).expanduser() if override else MODEL_DEFAULT


def fit_size(width: int, height: int, max_side: int = 640) -> tuple[int, int]:
    """Aspect-preserving detector size: never squash 16:9 into 640x266."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid frame size {width}x{height}")
    scale = min(1.0, max_side / max(width, height))
    return max(2, round(width * scale)), max(2, round(height * scale))


def load_detector(width: int = 640, height: int = 640) -> cv2.FaceDetectorYN:
    path = model_path()
    if not path.is_file():
        raise SubjectError(
            f"YuNet face model missing: {path} (set {MODEL_ENV} or use --profile anime)"
        )
    if hasattr(cv2, "utils"):
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    return cv2.FaceDetectorYN.create(str(path), "", (width, height), MIN_SCORE, 0.3, 5000)


def parse_faces(raw: object, width: int, height: int) -> tuple[FaceBox, ...]:
    """Turn YuNet's ndarray into typed boxes, rejecting out-of-range values."""
    if raw is None:
        return ()
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 15 or width <= 0 or height <= 0:
        raise ValueError(f"malformed face detections: {arr.shape}")
    boxes: list[FaceBox] = []
    for row in arr:
        x, y, w, h, score = row[0], row[1], row[2], row[3], row[-1]
        if w <= 0 or h <= 0 or score < 0.0 or score > 1.0:
            continue
        boxes.append(
            FaceBox(
                x=float((x + w / 2) / width),
                y=float((y + h / 2) / height),
                width=float(w / width),
                height=float(h / height),
                score=float(score),
            )
        )
    return tuple(box for box in boxes if 0.0 <= box.x <= 1.0 and 0.0 <= box.y <= 1.0)


def _detect_boxes(
    frame: np.ndarray, detector: cv2.FaceDetectorYN, *, aspect_preserve: bool
) -> tuple[FaceBox, ...]:
    height, width = frame.shape[:2]
    target = fit_size(width, height) if aspect_preserve else tuple(detector.getInputSize())
    if tuple(detector.getInputSize()) != target:
        detector.setInputSize(target)
    scaled = frame if (width, height) == target else cv2.resize(frame, target)
    found = detector.detect(np.ascontiguousarray(scaled))
    if not found or found[1] is None:
        return ()
    return parse_faces(found[1], target[0], target[1])


def subject_from_faces(
    boxes: tuple[FaceBox, ...], sampled: int, min_score: float = MIN_SCORE
) -> Subject | None:
    """Weighted centroid around the biggest face, so crowds do not drag the crop."""
    if sampled <= 0:
        raise ValueError("sampled frame count must be positive")
    strong = [b for b in boxes if b.score >= min_score]
    if not strong:
        return None
    anchor = max(strong, key=lambda b: b.mass)
    cluster = [b for b in strong if abs(b.x - anchor.x) <= 0.28]
    total = sum(b.mass for b in cluster)
    x = sum(b.x * b.mass for b in cluster) / total
    area = sum(b.area for b in cluster) / len(cluster)
    return Subject(x=round(x, 4), face_frac=1.0, face_area=round(area, 5), faces=len(cluster))


def saliency_subject(frame_bgr: np.ndarray) -> Subject:
    """Edge-energy fallback for anime, where YuNet finds no photoreal faces."""
    if frame_bgr.ndim != 3:
        raise ValueError("saliency needs a BGR frame")
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    energy = gx + gy
    total = float(energy.sum())
    if total < 1e-6:
        return Subject(x=0.5, face_frac=0.0, face_area=0.0, faces=0)
    height, width = energy.shape
    cols = np.arange(width, dtype=np.float32)[None, :]
    rows = np.arange(height, dtype=np.float32)[:, None]
    x = float((energy * cols).sum() / total / max(width - 1, 1))
    y = float((energy * rows).sum() / total / max(height - 1, 1))
    upper_bias = 1.0 + max(0.0, 0.5 - y)
    area = min(0.25, float(energy.mean()) * 3.0 * upper_bias)
    return Subject(x=round(x, 4), face_frac=1.0, face_area=round(area, 5), faces=0)


def detect_subject(
    frames_bgr: np.ndarray,
    detector: cv2.FaceDetectorYN | None,
    *,
    profile: str = "live",
) -> Subject:
    """Run the detector over sampled frames and aggregate one crop anchor."""
    if frames_bgr.ndim != 4 or frames_bgr.shape[0] == 0:
        raise ValueError("need non-empty (N,H,W,3) frames")
    hits: list[Subject] = []
    for frame in frames_bgr:
        boxes = _detect_boxes(frame, detector, aspect_preserve=True) if detector else ()
        subject = subject_from_faces(boxes, 1)
        if subject is None and profile == "anime":
            subject = saliency_subject(frame)
        if subject is not None and subject.face_frac > 0.0:
            hits.append(subject)
    if not hits:
        return Subject(x=0.5, face_frac=0.0, face_area=0.0, faces=0)
    x = float(np.median([s.x for s in hits]))
    area = float(np.mean([s.face_area for s in hits]))
    faces = max(s.faces for s in hits)
    return Subject(
        x=round(x, 4),
        face_frac=round(len(hits) / len(frames_bgr), 4),
        face_area=round(area, 5),
        faces=faces,
    )


def _pick_anchor(
    boxes: tuple[FaceBox, ...], prev_x: float, prev_area: float
) -> tuple[float, float] | None:
    """Keep the dominant close-up; drop tiny background extras across a turn."""
    strong = [b for b in boxes if b.score >= MIN_SCORE]
    if not strong:
        return None
    if prev_area > 0.0:
        kept = [b for b in strong if not (b.area < 0.25 * prev_area and abs(b.x - prev_x) > 0.25)]
        if not kept:
            return None
        strong = kept
    anchor = max(strong, key=lambda b: b.mass)
    return anchor.x, anchor.area


def _smooth(xs: np.ndarray, alpha: float, max_dx: float) -> tuple[float, ...]:
    out: list[float] = []
    prev = float(xs[0])
    for x in xs:
        ema = alpha * float(x) + (1.0 - alpha) * prev
        step = min(max(ema - prev, -max_dx), max_dx)
        prev = prev + step
        out.append(round(prev, 4))
    return tuple(out)


def track_subject_trajectory(
    frames_bgr: np.ndarray,
    detector: cv2.FaceDetectorYN | None,
    *,
    profile: str = "live",
    ema_alpha: float = 0.35,
    max_dx_per_frame: float = 0.04,
) -> tuple[float, ...]:
    """Per-frame normalised x with interpolation, EMA and a velocity clamp."""
    if frames_bgr.ndim != 4 or frames_bgr.shape[0] == 0:
        raise ValueError("need non-empty (N,H,W,3) frames")
    if not 0.0 < ema_alpha <= 1.0:
        raise ValueError("ema_alpha must be in (0,1]")
    if max_dx_per_frame <= 0.0:
        raise ValueError("max_dx_per_frame must be positive")
    raw: list[float] = []
    prev_x, prev_area = 0.5, 0.0
    for frame in frames_bgr:
        boxes = _detect_boxes(frame, detector, aspect_preserve=True) if detector else ()
        anchor = _pick_anchor(boxes, prev_x, prev_area)
        if anchor is None and profile == "anime":
            subject = saliency_subject(frame)
            if subject.face_frac > 0.0:
                anchor = (subject.x, subject.face_area)
        if anchor is None:
            raw.append(float("nan"))
        else:
            prev_x, prev_area = anchor
            raw.append(prev_x)
    values = np.asarray(raw, dtype=np.float64)
    known = np.flatnonzero(~np.isnan(values))
    if len(known) == 0:
        return tuple(0.5 for _ in range(len(values)))
    idx = np.arange(len(values))
    filled = np.interp(idx, known, values[known])
    return _smooth(filled, ema_alpha, max_dx_per_frame)


def _crop_x(subject_x: float, frame_w: int, crop: int) -> float:
    if not 0.0 <= subject_x <= 1.0:
        raise ValueError(f"subject_x outside [0,1]: {subject_x}")
    max_x = frame_w - crop
    if max_x < 0:
        raise ValueError(f"crop {crop} wider than frame {frame_w}")
    return min(max(subject_x * frame_w - crop / 2.0, 0.0), float(max_x))


def pan_crop_expr(
    trajectory: tuple[float, ...],
    frame_w: int,
    crop_size: int,
    fps: float,
    *,
    step: int = 6,
) -> str:
    """Emit a quoted piecewise-linear ffmpeg crop x expression, or a constant."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    xs = [_crop_x(x, frame_w, crop_size) for x in trajectory] or [_crop_x(0.5, frame_w, crop_size)]
    if len(xs) == 1 or max(xs) - min(xs) < 1.0:
        return f"{float(np.mean(xs)):.1f}"
    indices = list(range(0, len(xs), max(step, 1)))
    if indices[-1] != len(xs) - 1:
        indices.append(len(xs) - 1)
    points = [(i / fps, xs[i]) for i in indices]
    expr = f"{points[-1][1]:.2f}"
    for (t0, x0), (t1, x1) in zip(points[-2::-1], points[:0:-1], strict=True):
        span = max(t1 - t0, 1e-4)
        segment = f"({x0:.1f}+({x1 - x0:.1f})*(t-{t0:.4f})/{span:.4f})"
        expr = f"if(lt(t,{t1:.4f}),{segment},{expr})"
    return f"'{expr}'"


def crop_offset(subject_x: float, frame_w: int, crop: int) -> int:
    """Place the square crop so the subject sits on its centre line."""
    return round(_crop_x(subject_x, frame_w, crop))
