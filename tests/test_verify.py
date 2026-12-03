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
    from tuff_edit.subject import Subject

    calls: dict[str, object] = {}

    def fake_detector(width, height):
        calls["detector"] = (width, height)
        return None

    def fake_resize(frame, size):
        calls["resize"] = size
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)

    monkeypatch.setattr(verify, "load_detector", fake_detector)
    monkeypatch.setattr(verify.cv2, "resize", fake_resize)
    monkeypatch.setattr(verify, "detect_subject", lambda frames, detector: Subject(0.5, 0, 0, 0))
    centered_faces([np.zeros((1080, 1080, 3), dtype=np.uint8)])
    assert calls["detector"] == (400, 400)
    assert calls["resize"] == (400, 400)
