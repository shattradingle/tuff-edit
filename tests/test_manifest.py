import pytest

from tuff_edit.manifest import (
    ManifestError,
    RenderManifest,
    SegmentRecord,
    manifest_from_dict,
    manifest_to_dict,
)
from tuff_edit.models import SourceIndexError
from tuff_edit.verify import check_selection


def sig(level: float) -> tuple[float, ...]:
    return tuple(level for _ in range(64))


def make_manifest(starts, *, face_frac: float = 1.0) -> RenderManifest:
    return RenderManifest(
        hook_start=2576.4,
        hook_end=2586.42,
        hook_len=7.26,
        final=18.56,
        fps=30,
        segments=tuple(
            SegmentRecord(
                index=i,
                source_start=s,
                frames=10,
                duration=0.3333,
                face_frac=face_frac,
                signature=sig(0.2 + i * 0.05),
                crop_x=560,
            )
            for i, s in enumerate(starts)
        ),
    )


def test_manifest_round_trip_and_gap_check() -> None:
    manifest = make_manifest([10.0, 100.0, 200.0])
    assert manifest_from_dict(manifest_to_dict(manifest)) == manifest
    check_selection(manifest, min_gap=45.0)


def test_check_selection_rejects_reused_or_close_shots() -> None:
    with pytest.raises(ManifestError):
        check_selection(make_manifest([10.0, 100.0, 100.0]), min_gap=45.0)
    with pytest.raises(ManifestError):
        check_selection(make_manifest([10.0, 60.0]), min_gap=75.0)


def test_check_selection_rejects_weak_faces() -> None:
    with pytest.raises(ManifestError):
        check_selection(make_manifest([10.0, 100.0], face_frac=0.0), min_gap=45.0)


def test_check_selection_single_shot_has_zero_gap() -> None:
    report = check_selection(make_manifest([10.0]), min_gap=45.0)
    assert report["min_movie_gap"] == 0.0


def test_manifest_rejects_non_object() -> None:
    with pytest.raises(ManifestError):
        manifest_from_dict([])


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"segments": []},
        {"segments": [{"index": 0}]},
        {
            "hook_start": 1.0,
            "hook_end": 2.0,
            "hook_len": 1.0,
            "final": 2.0,
            "fps": 30,
            "segments": [
                {
                    "index": 0,
                    "source_start": 1.0,
                    "frames": 1,
                    "duration": 0.1,
                    "face_frac": 1.0,
                    "signature": [0.1],
                    "crop_x": 0,
                }
            ],
        },
    ],
)
def test_manifest_from_dict_rejects_malformed(payload) -> None:
    with pytest.raises(ManifestError):
        manifest_from_dict(payload)


def test_manifest_rejects_signature_that_is_not_a_list() -> None:
    payload = manifest_to_dict(make_manifest([10.0]))
    payload["segments"][0]["signature"] = "nope"
    with pytest.raises(ManifestError):
        manifest_from_dict(payload)


def test_source_index_helpers_do_not_leak_into_manifest() -> None:
    with pytest.raises(SourceIndexError):
        from tuff_edit.models import index_from_dict

        index_from_dict({"source": "x", "body_start": 0, "body_end": 1, "candidates": []})
