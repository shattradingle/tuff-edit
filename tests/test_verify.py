import json
from pathlib import Path

import numpy as np
import pytest

from tuff_edit.asr import Segment, Transcript
from tuff_edit.hook import blocks_from_dict, plan_hook_blocks
from tuff_edit.verify import (
    audio_drop_ratio,
    bright_fraction,
    centered_faces,
    drop_has_no_speech,
    frame_picks,
    gray_signature,
    max_pair_similarity,
)

PRESET = Path(__file__).resolve().parents[1] / "presets" / "example_speech_hook.json"


def preset_hook():
    return plan_hook_blocks(blocks_from_dict(json.loads(PRESET.read_text(encoding="utf-8"))))


def test_frame_picks_starts_at_the_peak_cue() -> None:
    picks = frame_picks(preset_hook(), 6.91, 18.56, 30)
    assert picks[0] == pytest.approx(5.71, abs=0.01)
    assert all(0.1 < t < 18.41 for t in picks)


def test_frame_picks_without_hook_uses_hook_proportion() -> None:
    picks = frame_picks(None, 7.26, 18.56, 30)
    assert picks[0] == pytest.approx(3.99, abs=0.02)


def test_bright_fraction_counts_white_subtitles() -> None:
    white = np.full((100, 100, 3), 255, dtype=np.uint8)
    black = np.zeros((100, 100, 3), dtype=np.uint8)
    assert bright_fraction(white) == pytest.approx(1.0)
    assert bright_fraction(black) == 0.0


def test_gray_signature_has_64_cells() -> None:
    frame = np.full((400, 400, 3), 128, dtype=np.uint8)
    assert len(gray_signature(frame)) == 64


def test_max_pair_similarity_ignores_empty_signatures() -> None:
    assert max_pair_similarity([]) == 0.0
    assert max_pair_similarity([tuple([0.5] * 64)]) == 0.0
    a = tuple([0.5] * 64)
    assert max_pair_similarity([a, a]) == pytest.approx(1.0)


def test_centered_faces_on_square_blank_frames(monkeypatch) -> None:
    import tuff_edit.verify as verify

    class _NoFace:
        def getInputSize(self):
            return (400, 400)

        def setInputSize(self, _size):
            pass

        def detect(self, _frame):
            return (0, None)

    monkeypatch.setattr(verify, "load_detector", lambda _w, _h: _NoFace())
    frames = [np.zeros((400, 400, 3), dtype=np.uint8) for _ in range(2)]
    face_frac, offset = centered_faces(frames)
    assert face_frac == 0.0
    assert offset == 1.0


def test_centered_faces_empty_frames() -> None:
    assert centered_faces([]) == (0.0, 1.0)


def test_audio_drop_ratio_returns_zero_for_short_signal(monkeypatch) -> None:
    import tuff_edit.verify as verify

    monkeypatch.setattr(
        verify, "decode_audio", lambda path, rate: np.zeros(16000, dtype=np.float32)
    )
    assert audio_drop_ratio(Path("missing.mp4"), 7.26) == 0.0


def test_drop_has_no_speech() -> None:
    silent = Transcript("x", "m", "en", 10.0, ())
    loud = Transcript("x", "m", "en", 10.0, (Segment(0.0, 1.0, "hello"),))
    assert drop_has_no_speech(silent) is True
    assert drop_has_no_speech(loud) is False


def test_centered_faces_uses_a_400_square_detector(monkeypatch) -> None:
    import tuff_edit.verify as verify

    requested_sizes: list[tuple[int, int]] = []
    seen_shapes: list[tuple[int, int]] = []

    class _RecordingDetector:
        def __init__(self, width: int, height: int, box_x: float) -> None:
            self._size = (width, height)
            self._box_x = box_x

        def getInputSize(self) -> tuple[int, int]:
            return self._size

        def setInputSize(self, size: tuple[int, int]) -> None:
            self._size = tuple(size)

        def detect(self, frame: np.ndarray) -> tuple[int, np.ndarray]:
            h, w = frame.shape[:2]
            seen_shapes.append((w, h))
            row = np.zeros((1, 15), dtype=np.float32)
            row[0, 0] = self._box_x
            row[0, 1] = 100.0
            row[0, 2] = 120.0
            row[0, 3] = 120.0
            row[0, -1] = 0.92
            return (1, row)

    def fake_load(width: int, height: int) -> _RecordingDetector:
        requested_sizes.append((width, height))
        # Center of box = (200 + 60) / 400 = 0.65 -> off-centre = 0.15
        return _RecordingDetector(width, height, box_x=200.0)

    monkeypatch.setattr(verify, "load_detector", fake_load)
    frames = [np.full((1080, 1080, 3), 90, dtype=np.uint8) for _ in range(2)]
    face_frac, off_centre = centered_faces(frames, profile="live")
    assert requested_sizes == [(400, 400)]
    assert seen_shapes == [(400, 400), (400, 400)]
    assert face_frac == pytest.approx(1.0)
    assert off_centre == pytest.approx(0.15, abs=0.005)


def test_centered_faces_anime_uses_saliency_without_loading_yunet(monkeypatch) -> None:
    import tuff_edit.verify as verify

    def fail_load(*_args, **_kwargs):
        raise AssertionError("anime profile must not load YuNet in centered_faces")

    monkeypatch.setattr(verify, "load_detector", fail_load)
    frame = np.zeros((1080, 1080, 3), dtype=np.uint8)
    frame[200:800, 440:640] = 240
    face_frac, off_centre = centered_faces([frame], profile="anime")
    assert face_frac == pytest.approx(1.0)
    assert off_centre < 0.10
