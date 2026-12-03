import itertools

import pytest

from tuff_edit.models import (
    BuildError,
    Candidate,
    RecipeError,
    SelectThresholds,
    SourceIndex,
    SourceIndexError,
    index_from_dict,
    index_to_dict,
    recipe_from_dict,
    recipe_to_dict,
    thresholds_for,
)


def recipe_dict() -> dict:
    return {
        "name": "ref",
        "source": "/tmp/ref.mp4",
        "audio": "/tmp/ref.m4a",
        "duration": 3.0,
        "fps": 30.0,
        "width": 1080,
        "height": 1080,
        "cuts": [1.0, 2.0],
        "onsets": [0.1, 1.0],
        "drops": [{"time": 2.0, "strength": 3.0}],
        "flash_times": [2.0],
        "shots": [
            {
                "index": i,
                "start": a,
                "end": b,
                "motion": 0.01,
                "luminance": 0.2,
                "contrast": 0.02,
            }
            for i, (a, b) in enumerate(itertools.pairwise([0.0, 1.0, 2.0, 3.0]))
        ],
        "stats": {"ramp_ratio": 2.0, "slow_pct": 50.0, "flashes": 1, "mean_lum": 0.2},
    }


def index_dict() -> dict:
    return {
        "source": "/tmp/s.mp4",
        "body_start": 0.0,
        "body_end": 10.0,
        "candidates": [
            {
                "start": 1.0,
                "max_len": 2.6,
                "motion": 0.1,
                "luminance": 0.2,
                "contrast": 0.03,
                "score": 1.0,
                "face_frac": 1.0,
                "face_area": 0.05,
                "signature": [0.5] * 64,
            }
        ],
    }


def test_recipe_roundtrip() -> None:
    recipe = recipe_from_dict(recipe_dict())
    assert recipe.cuts == (1.0, 2.0)
    assert recipe.shots[2].duration == 1.0
    assert recipe_to_dict(recipe)["stats"]["mean_lum"] == 0.2


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("cuts"),
        lambda d: d.update(cuts=[2.0, 1.0]),
        lambda d: d.update(cuts=[0.5, 3.0]),
        lambda d: d.update(cuts=[0.5, True]),
        lambda d: d.update(shots=[{"index": 0}]),
        lambda d: d["stats"].pop("slow_pct"),
    ],
)
def test_recipe_rejects_malformed(mutate) -> None:
    data = recipe_dict()
    mutate(data)
    with pytest.raises(RecipeError):
        recipe_from_dict(data)


def test_recipe_rejects_non_object() -> None:
    with pytest.raises(RecipeError):
        recipe_from_dict([])


def test_index_roundtrip() -> None:
    index = index_from_dict(index_dict())
    assert index.candidates[0].face_area == 0.05
    assert index_to_dict(index)["candidates"][0]["signature"] == [0.5] * 64


def test_index_rejects_empty_candidates() -> None:
    with pytest.raises(SourceIndexError):
        index_from_dict({"source": "x", "body_start": 0.0, "body_end": 1.0, "candidates": []})


def test_index_rejects_partial_candidate() -> None:
    payload = index_dict()
    payload["candidates"] = [{"start": 1.0}]
    with pytest.raises(SourceIndexError):
        index_from_dict(payload)


@pytest.mark.parametrize("field", ["subject_x", "face_frac"])
def test_index_rejects_out_of_range_fraction(field: str) -> None:
    payload = index_dict()
    payload["candidates"][0][field] = 1.5
    with pytest.raises(SourceIndexError):
        index_from_dict(payload)


def test_index_rejects_bad_signature_length() -> None:
    payload = index_dict()
    payload["candidates"][0]["signature"] = [0.1]
    with pytest.raises(SourceIndexError):
        index_from_dict(payload)


def test_thresholds_are_profile_specific() -> None:
    live = thresholds_for("live")
    anime = thresholds_for("anime")
    assert live.min_face_area == 0.035
    assert live.min_face_frac == 0.60
    assert anime.min_face_area < live.min_face_area
    assert isinstance(live, SelectThresholds)


def test_unknown_profile_raises_build_error() -> None:
    with pytest.raises(BuildError):
        thresholds_for("cartoon")


def test_source_index_is_frozen() -> None:
    index = SourceIndex("x", 0.0, 1.0, (Candidate(1.0, 2.0, 0.1, 0.2, 0.3, 0.4),))
    with pytest.raises(AttributeError):
        index.source = "y"
