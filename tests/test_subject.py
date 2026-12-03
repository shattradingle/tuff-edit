import numpy as np
import pytest

from tuff_edit.subject import (
    crop_offset,
    detect_subject,
    fit_size,
    pan_crop_expr,
    parse_faces,
    saliency_subject,
    subject_from_faces,
    track_subject_trajectory,
)

FRAME_W = 160
FRAME_H = 90


def face_row(cx: float, cy: float, area: float, score: float = 0.9) -> list[float]:
    side = float(np.sqrt(area))
    row = [0.0] * 15
    row[0] = (cx - side / 2) * FRAME_W
    row[1] = (cy - side / 2) * FRAME_H
    row[2] = side * FRAME_W
    row[3] = side * FRAME_H
    row[-1] = score
    return row


class FakeDetector:
    """Minimal YuNet stand-in: returns one queued detection list per frame."""

    def __init__(self, faces_per_frame: list[list[list[float]]]) -> None:
        self.faces_per_frame = list(faces_per_frame)
        self.size = (FRAME_W, FRAME_H)

    def getInputSize(self):
        return self.size

    def setInputSize(self, size):
        self.size = tuple(size)

    def detect(self, frame):
        faces = self.faces_per_frame.pop(0)
        if not faces:
            return (0, None)
        return (1, np.asarray(faces, dtype=np.float32))


def frames(count: int) -> np.ndarray:
    return np.zeros((count, FRAME_H, FRAME_W, 3), dtype=np.uint8)


def test_fit_size_preserves_aspect() -> None:
    assert fit_size(1920, 1080) == (640, 360)
    assert fit_size(1080, 1080) == (640, 640)
    assert fit_size(320, 180) == (320, 180)
    with pytest.raises(ValueError):
        fit_size(0, 10)


def test_subject_from_faces_uses_weighted_anchor() -> None:
    boxes = parse_faces(
        np.asarray([face_row(0.6, 0.4, 0.2), face_row(0.62, 0.4, 0.1)], dtype=np.float32),
        FRAME_W,
        FRAME_H,
    )
    subject = subject_from_faces(boxes, 1)
    assert subject is not None
    assert 0.58 < subject.x < 0.63
    assert subject.faces == 2


def test_subject_from_faces_rejects_weak_detections() -> None:
    boxes = parse_faces(np.asarray([face_row(0.3, 0.3, 0.1, score=0.2)]), FRAME_W, FRAME_H)
    assert subject_from_faces(boxes, 1) is None


def test_subject_from_faces_validates_sampled_count() -> None:
    with pytest.raises(ValueError):
        subject_from_faces((), 0)


def test_parse_faces_tolerates_none_and_rejects_shape() -> None:
    assert parse_faces(None, 10, 10) == ()
    with pytest.raises(ValueError):
        parse_faces(np.zeros((2, 3)), 10, 10)


def test_trajectory_interpolates_missed_frames() -> None:
    big = face_row(0.5, 0.4, 0.2)
    detector = FakeDetector([[big], [], [big], [], [big]])
    xs = track_subject_trajectory(frames(5), detector)
    assert all(abs(x - 0.5) < 0.02 for x in xs)


def test_trajectory_rejects_distant_background_face() -> None:
    big = face_row(0.6, 0.4, 0.2)
    tiny_far = face_row(0.1, 0.4, 0.01)
    detector = FakeDetector([[big], [tiny_far], [big]])
    xs = track_subject_trajectory(frames(3), detector)
    assert all(abs(x - 0.6) < 0.02 for x in xs)


def test_trajectory_clamps_velocity() -> None:
    detector = FakeDetector([[face_row(0.5, 0.4, 0.2)], [face_row(0.9, 0.4, 0.2)]])
    xs = track_subject_trajectory(frames(2), detector, max_dx_per_frame=0.04)
    assert xs[1] - xs[0] <= 0.0401
    assert xs[1] > xs[0]


def test_trajectory_ema_smooths_a_jump() -> None:
    detector = FakeDetector(
        [[face_row(0.5, 0.4, 0.2)], [face_row(0.9, 0.4, 0.2)], [face_row(0.5, 0.4, 0.2)]]
    )
    xs = track_subject_trajectory(frames(3), detector, ema_alpha=0.2, max_dx_per_frame=1.0)
    assert 0.5 < xs[1] < 0.9


def test_trajectory_without_detections_returns_centre() -> None:
    detector = FakeDetector([[], [], []])
    assert track_subject_trajectory(frames(3), detector) == (0.5, 0.5, 0.5)


def test_trajectory_anime_falls_back_to_saliency() -> None:
    patch = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    patch[:, 60:120] = 255
    frames_in = np.stack([patch, patch])
    detector = FakeDetector([[], []])
    xs = track_subject_trajectory(frames_in, detector, profile="anime")
    assert len(xs) == 2
    assert 0.35 < xs[0] < 0.65


def test_trajectory_validates_inputs() -> None:
    with pytest.raises(ValueError):
        track_subject_trajectory(np.zeros((0, 5, 5, 3)), None)
    with pytest.raises(ValueError):
        track_subject_trajectory(frames(1), None, ema_alpha=0.0)
    with pytest.raises(ValueError):
        track_subject_trajectory(frames(1), None, max_dx_per_frame=0.0)


def test_saliency_subject_handles_blank_and_edged_frames() -> None:
    blank = saliency_subject(np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8))
    assert blank.face_frac == 0.0
    edged = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    edged[:, 100:] = 255
    subject = saliency_subject(edged)
    assert subject.face_frac == 1.0
    assert subject.x > 0.6


def test_detect_subject_aggregates_faces() -> None:
    detector = FakeDetector([[face_row(0.5, 0.4, 0.04)]] * 3)
    subject = detect_subject(frames(3), detector)
    assert subject.face_frac == 1.0
    assert subject.face_area == pytest.approx(0.04, abs=1e-3)


def test_detect_subject_anime_fallback_without_model() -> None:
    patch = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    patch[:, 60:100] = 255
    subject = detect_subject(np.stack([patch]), None, profile="anime")
    assert subject.face_frac == 1.0


def test_pan_crop_expr_static_is_constant() -> None:
    assert pan_crop_expr((0.5, 0.5, 0.5), 1920, 800, 8.0) == "560.0"


def test_pan_crop_expr_moving_is_piecewise_linear() -> None:
    expr = pan_crop_expr((0.2, 0.8), 1920, 800, 8.0, step=1)
    assert expr.startswith("'if(")
    assert "lt(t," in expr


def test_pan_crop_expr_empty_returns_centre() -> None:
    assert pan_crop_expr((), 1920, 800, 8.0) == "560.0"


def test_pan_crop_expr_rejects_bad_fps() -> None:
    with pytest.raises(ValueError):
        pan_crop_expr((0.5,), 1920, 800, 0.0)


def test_crop_offset_clamps_and_validates() -> None:
    assert crop_offset(0.0, 1920, 800) == 0
    assert crop_offset(1.0, 1920, 800) == 1120
    assert crop_offset(0.5, 1920, 800) == 560
    with pytest.raises(ValueError):
        crop_offset(1.5, 1920, 800)
    with pytest.raises(ValueError):
        crop_offset(0.5, 100, 800)
