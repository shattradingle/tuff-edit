import numpy as np
import pytest

from tuff_edit.index_source import (
    Scan,
    _features,
    acceptable,
    detector_for,
    diverse,
    scan_window,
    score_candidate,
    seed_times,
)
from tuff_edit.keymoments import KeyMoment
from tuff_edit.media import MediaError
from tuff_edit.models import SelectThresholds, thresholds_for
from tuff_edit.subject import SubjectError


def features(**overrides) -> dict[str, float]:
    base = {
        "luminance": 0.20,
        "contrast": 0.020,
        "black_frac": 0.0,
        "static_pct": 0.0,
        "motion": 0.01,
        "max_diff": 0.1,
        "face_frac": 1.0,
        "face_area": 0.05,
        "key_weight": 0.3,
    }
    base.update(overrides)
    return base


def scan(time: float, weight: float = 0.3, score: float = 1.0) -> Scan:
    return Scan(
        time=time,
        motion=0.01,
        luminance=0.2,
        contrast=0.02,
        black_frac=0.0,
        static_pct=0.0,
        max_diff=0.1,
        max_len=2.6,
        subject_x=0.5,
        face_frac=1.0,
        face_area=0.05,
        key_weight=weight,
        signature=tuple(0.5 for _ in range(64)),
    )


def test_acceptable_keeps_a_dark_rooftop_but_not_a_dark_hallway() -> None:
    rooftop = features(luminance=0.10, contrast=0.005, face_area=0.12, key_weight=2.4)
    hallway = features(luminance=0.10, contrast=0.005, face_area=0.001, key_weight=0.3)
    assert acceptable(rooftop) is True
    assert acceptable(hallway) is False


def test_acceptable_uses_profile_thresholds() -> None:
    medium = features(face_area=0.01)
    assert acceptable(medium, thresholds_for("live")) is False
    assert acceptable(medium, thresholds_for("anime")) is True


def test_acceptable_rejects_black_or_static_windows() -> None:
    assert acceptable(features(black_frac=0.5)) is False
    assert acceptable(features(static_pct=80.0)) is False
    assert acceptable(features(max_diff=0.7)) is False


def test_score_candidate_rewards_face_area_without_a_cap() -> None:
    small = score_candidate(features(face_area=0.08))
    large = score_candidate(features(face_area=0.20))
    assert large - small == pytest.approx(1.2)


def test_score_candidate_penalises_black_and_static_frames() -> None:
    clean = score_candidate(features())
    assert score_candidate(features(black_frac=0.4)) < clean
    assert score_candidate(features(static_pct=90.0)) < clean


def test_features_does_not_clamp_static_pct() -> None:
    frames = np.full((4, 90, 160), 0.4, dtype=np.float32)
    assert _features(frames)["static_pct"] == 100.0


def test_seed_times_without_moments_is_still_a_grid() -> None:
    seeds = seed_times((), 0.0, 100.0, 12)
    assert len(seeds) == 12
    assert all(weight == 0.35 for _, weight in seeds)


def test_seed_times_keeps_curated_weights() -> None:
    moment = KeyMoment("action_peak", 10.0, 20.0, 5.0, ("action",))
    seeds = seed_times((moment,), 0.0, 100.0, 4)
    assert any(weight == 5.0 for _, weight in seeds)
    assert len(seeds) > 4


def test_diverse_respects_gap_and_count() -> None:
    chosen = diverse([scan(0.0), scan(0.5), scan(10.0), scan(11.0)], count=2, min_gap=1.0)
    assert len(chosen) == 2
    assert all(abs(a.time - b.time) >= 1.0 for a in chosen for b in chosen if a is not b)


def test_scan_as_features_has_no_media_fields() -> None:
    feats = scan(1.0).as_features()
    assert "signature" not in feats
    assert feats["face_area"] == 0.05


def test_scan_window_returns_none_when_decode_fails(monkeypatch) -> None:
    import tuff_edit.index_source as index

    def boom(*args, **kwargs):
        raise MediaError("decode failed")

    monkeypatch.setattr(index, "decode_gray", boom)
    assert scan_window("/tmp/x.mp4", 1.0, 0.5, 0.3, None, "live") is None


def test_detector_for_anime_degrades_to_none(monkeypatch) -> None:
    import tuff_edit.index_source as index

    monkeypatch.setattr(
        index, "load_detector", lambda: (_ for _ in ()).throw(SubjectError("no model"))
    )
    index._local.detector = None
    assert detector_for("anime") is None
    index._local.detector = None
    with pytest.raises(SubjectError):
        detector_for("live")


def test_thresholds_dataclass_is_used_for_face_gates() -> None:
    gate = SelectThresholds(0.5, 0.02)
    assert acceptable(features(face_frac=0.4), gate) is False
    assert acceptable(features(face_area=0.01), gate) is False
