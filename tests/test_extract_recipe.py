import numpy as np
import pytest

from tuff_edit.extract_recipe import shot_stats


def test_shot_stats_returns_one_record_per_boundary() -> None:
    frames = np.random.default_rng(1).random((90, 90, 160), dtype=np.float32)
    shots = shot_stats(frames, 30.0, (1.0,), 2.0)
    assert len(shots) == 2
    assert shots[0].start == 0.0 and shots[1].end == 2.0
    assert all(shot.duration > 0 for shot in shots)


def test_shot_stats_rejects_short_shot() -> None:
    frames = np.zeros((3, 90, 160), dtype=np.float32)
    with pytest.raises(ValueError):
        shot_stats(frames, 30.0, (0.033, 0.066), 0.1)
