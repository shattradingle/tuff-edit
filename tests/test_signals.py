import numpy as np
import pytest

from tuff_edit.signals import (
    beat_sync,
    contrast,
    flash_times,
    frame_signature,
    onset_peaks,
    signature_similarity,
    snap_cuts,
    video_metrics,
    window_features,
)


def test_silence_has_no_onsets() -> None:
    times, strengths = onset_peaks(np.zeros(16000, dtype=np.float32), 16000)
    assert times == ()
    assert strengths == ()


def test_tone_bursts_produce_onsets() -> None:
    sr = 16000
    signal = np.zeros(sr, dtype=np.float32)
    t = np.arange(sr) / sr
    signal[(t >= 0.3) & (t < 0.45)] = 0.5 * np.sin(2 * np.pi * 440 * t[(t >= 0.3) & (t < 0.45)])
    signal[(t >= 0.7) & (t < 0.85)] = 0.5 * np.sin(2 * np.pi * 440 * t[(t >= 0.7) & (t < 0.85)])
    times, _ = onset_peaks(signal, sr)
    assert len(times) >= 2
    assert any(abs(x - 0.3) < 0.05 for x in times)
    assert any(abs(x - 0.7) < 0.05 for x in times)


def test_video_metrics_on_flat_frames() -> None:
    frames = np.full((10, 90, 160), 0.5, dtype=np.float32)
    m = video_metrics(frames, 30.0, ())
    assert m.mean_lum == pytest.approx(0.5)
    assert m.p50_mot == 0.0
    assert m.slow_pct == 100.0
    assert m.flashes == 0


def test_flash_detection_ignores_cut_frames() -> None:
    frames = np.full((10, 90, 160), 0.2, dtype=np.float32)
    frames[4] = 0.9
    plain = flash_times(frames, 30.0, ())
    masked = flash_times(frames, 30.0, (4 / 30,))
    assert len(plain) == 2
    assert masked == ()


def test_window_features_needs_two_frames() -> None:
    with pytest.raises(ValueError):
        window_features(np.zeros((1, 90, 160), dtype=np.float32))


def test_contrast_prefers_detail() -> None:
    flat = np.full((2, 90, 160), 0.5, dtype=np.float32)
    rng = np.random.default_rng(3)
    noisy = rng.random((2, 90, 160), dtype=np.float32)
    assert contrast(noisy) > contrast(flat)


def test_beat_sync_empty_inputs() -> None:
    result = beat_sync((), ())
    assert result.med_err_ms == -1.0
    exact = beat_sync((1.0,), (1.0, 1.1))
    assert exact.med_err_ms == 0.0
    assert exact.pct_80ms == 100.0


def test_snap_cuts_moves_close_cuts_and_rejects_collapse() -> None:
    assert snap_cuts((1.0, 2.0), (1.02, 2.4)) == (1.02, 2.0)
    with pytest.raises(ValueError):
        snap_cuts((1.0, 1.001), (1.0, 1.001))


def test_frame_signature_grid_and_validation() -> None:
    ramp = np.tile(np.linspace(0.0, 1.0, 64), (64, 1))
    a = frame_signature(ramp)
    assert len(a) == 64
    assert signature_similarity(a, a) == 1.0
    assert signature_similarity(a, tuple(reversed(a))) < 0.9
    with pytest.raises(ValueError):
        signature_similarity(a, ())
    with pytest.raises(ValueError):
        frame_signature(np.zeros((2, 2)))
