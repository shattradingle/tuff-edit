import json
from pathlib import Path

import pytest

from tuff_edit.keymoments import KeyMomentError, load_moments, moment_from_dict, moments_from_dict


def test_moment_from_dict_accepts_valid_entry() -> None:
    moment = moment_from_dict(
        {"name": "roof", "start": 1.0, "end": 2.0, "weight": 3.0, "tags": ["dark"]},
        "moments[0]",
    )
    assert moment.duration == 1.0
    assert moment.tags == ("dark",)


@pytest.mark.parametrize(
    "payload",
    [
        {"start": 1.0, "end": 2.0, "weight": 3.0},
        {"name": "x", "start": 2.0, "end": 1.0, "weight": 3.0},
        {"name": "x", "start": 1.0, "end": 2.0, "weight": 0.0},
        {"name": "x", "start": 1.0, "end": 2.0, "weight": 3.0, "tags": [1]},
    ],
)
def test_moment_from_dict_rejects_malformed(payload) -> None:
    with pytest.raises(KeyMomentError):
        moment_from_dict(payload, "moments[0]")


def test_moments_from_dict_requires_non_empty_list() -> None:
    with pytest.raises(KeyMomentError):
        moments_from_dict({})
    with pytest.raises(KeyMomentError):
        moments_from_dict({"moments": []})


def test_load_moments_reads_json(tmp_path: Path) -> None:
    path = tmp_path / "moments.json"
    path.write_text(
        json.dumps({"moments": [{"name": "x", "start": 1, "end": 2, "weight": 2, "tags": []}]}),
        encoding="utf-8",
    )
    assert len(load_moments(path)) == 1


def test_load_moments_rejects_missing(tmp_path: Path) -> None:
    with pytest.raises(KeyMomentError):
        load_moments(tmp_path / "missing.json")
