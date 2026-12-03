import itertools

import pytest

from tuff_edit.edit import (
    Plan,
    Segment,
    body_bounds,
    build_plan,
    grade_for_profile,
    hook_filter,
    interp_filters,
    manifest_from_plan,
    plan_segments,
    segment_filter,
    shot_style,
    top_drops,
)
from tuff_edit.hook import CueSpec, SpeechBlock, plan_hook_blocks
from tuff_edit.models import (
    BuildError,
    Candidate,
    Drop,
    SelectThresholds,
    SourceIndex,
    recipe_from_dict,
)
from tuff_edit.selection import select_candidates


def make_recipe(cuts, duration: float):
    edges = [0.0, *cuts, duration]
    shots = [
        {
            "index": i,
            "start": a,
            "end": b,
            "motion": 0.01,
            "luminance": 0.2,
            "contrast": 0.02,
        }
        for i, (a, b) in enumerate(itertools.pairwise(edges))
    ]
    return recipe_from_dict(
        {
            "name": "ref",
            "source": "/tmp/ref.mp4",
            "audio": "/tmp/ref.m4a",
            "duration": duration,
            "fps": 30.0,
            "width": 1080,
            "height": 1080,
            "cuts": cuts,
            "onsets": [0.1],
            "drops": [],
            "flash_times": [],
            "shots": shots,
            "stats": {"ramp_ratio": 1.0, "slow_pct": 0.0, "flashes": 0, "mean_lum": 0.2},
        }
    )


def sig(level: float) -> tuple[float, ...]:
    return tuple(level for _ in range(64))


def make_index(
    starts,
    *,
    max_len: float = 2.6,
    face_frac: float = 1.0,
    face_area: float = 0.05,
    signatures=None,
) -> SourceIndex:
    return SourceIndex(
        source="/tmp/source.mp4",
        body_start=0.0,
        body_end=1000.0,
        candidates=tuple(
            Candidate(
                start=s,
                max_len=max_len,
                motion=0.02 + i * 0.01,
                luminance=0.2 + i * 0.02,
                contrast=0.03,
                score=0.5 + i * 0.01,
                subject_x=0.6,
                face_frac=face_frac,
                face_area=face_area,
                signature=(signatures[i] if signatures else sig(0.1 + i * 0.2)),
            )
            for i, s in enumerate(starts)
        ),
    )


def make_hook():
    blocks = (SpeechBlock(10.0, 11.0, (CueSpec(0.0, 1.0, "line", True),)),)
    return plan_hook_blocks(blocks)


def test_body_bounds_shift_and_quantise() -> None:
    recipe = make_recipe([1.0, 2.0], 3.0)
    bounds = body_bounds(recipe, 7.8, 30)
    assert bounds[0] == 7.8
    assert bounds[-1] == 10.8
    assert all(b > a for a, b in itertools.pairwise(bounds))


def test_bounds_stay_increasing_on_tiny_cuts() -> None:
    recipe = make_recipe([0.02, 0.03], 1.0)
    bounds = body_bounds(recipe, 0.0, 30)
    assert all(b > a for a, b in itertools.pairwise(bounds))


def test_top_drops_thins_a_strobe() -> None:
    drops = [Drop(0.1, 50.0), Drop(0.15, 90.0), Drop(1.0, 80.0)]
    assert top_drops(drops, count=2, min_gap=0.3) == (0.15, 1.0)


def test_shot_style_punishes_a_major_cut() -> None:
    assert shot_style(0.0, 20, (0.0,)) == (0.13, 1.8)
    assert shot_style(0.0, 3, (9.0,)) == (0.075, 0.7)
    assert shot_style(0.0, 10, (9.0,)) == (0.05, 0.5)


def test_select_candidates_enforces_movie_gap_and_uniqueness() -> None:
    recipe = make_recipe([0.5, 1.0], 2.0)
    picks = select_candidates(recipe, make_index([10.0, 100.0, 200.0]))
    assert len(picks) == 3
    assert min(abs(a.start - b.start) for a, b in itertools.combinations(picks, 2)) >= 75
    with pytest.raises(BuildError):
        select_candidates(recipe, make_index([10.0, 20.0, 30.0]))


def test_select_candidates_rejects_background_shots() -> None:
    recipe = make_recipe([0.5, 1.0], 2.0)
    with pytest.raises(BuildError):
        select_candidates(recipe, make_index([10.0, 100.0, 200.0], face_frac=0.0, face_area=0.0))


def test_select_candidates_relaxes_face_gate_with_warning(caplog) -> None:
    recipe = make_recipe([0.5, 1.0], 2.0)
    picks = select_candidates(recipe, make_index([10.0, 100.0, 200.0], face_area=0.01))
    assert len(picks) == 3
    assert "relaxing face gate" in caplog.text


def test_select_candidates_rejects_similar_frames_and_short_windows() -> None:
    recipe = make_recipe([0.5, 1.0], 2.0)
    same = [sig(0.3), sig(0.3), sig(0.8)]
    with pytest.raises(BuildError):
        select_candidates(recipe, make_index([10.0, 100.0, 200.0], signatures=same))
    with pytest.raises(BuildError):
        select_candidates(recipe, make_index([10.0, 100.0, 200.0], max_len=0.4))


def test_select_candidates_can_exclude_a_requested_window() -> None:
    recipe = make_recipe([0.5, 1.0], 2.0)
    picks = select_candidates(
        recipe,
        make_index([520.0, 100.0, 200.0, 300.0]),
        exclude=((500.0, 600.0),),
    )
    assert all(p.start < 500.0 or p.start > 600.0 for p in picks)


def test_plan_segments_has_no_hidden_default_exclusion_window() -> None:
    recipe = make_recipe([1.0, 2.0], 3.0)
    segments = plan_segments(
        recipe,
        make_index([2600.0, 100.0, 200.0]),
        6.0,
        1920,
        800,
        30,
        (0.0,),
    )
    assert len(segments) == 3
    assert 2600.0 in {seg.source_start for seg in segments}


def test_select_candidates_prefers_close_up_for_long_holds() -> None:
    recipe = make_recipe([0.3, 2.0], 3.0)
    index = make_index([10.0, 100.0, 200.0])
    picks = select_candidates(recipe, index, thresholds=SelectThresholds(0.1, 0.01))
    assert len(picks) == 3


def test_plan_segments_keeps_frame_math_and_subject_crop() -> None:
    recipe = make_recipe([1.0, 2.0], 3.0)
    segments = plan_segments(recipe, make_index([10.0, 100.0, 200.0]), 7.267, 1920, 800, 30, (0.0,))
    assert sum(s.frames for s in segments) == 90
    assert all(0 <= s.crop_x <= 1120 for s in segments)
    assert segments[0].punch == 0.13


def test_plan_segments_uses_dynamic_square_crop() -> None:
    recipe = make_recipe([1.0, 2.0], 3.0)
    crop_size = min(1920, 1080)
    segments = plan_segments(
        recipe, make_index([10.0, 100.0, 200.0]), 7.267, 1920, crop_size, 30, (0.0,)
    )
    assert all(seg.crop_size == 1080 for seg in segments)
    assert all(0 <= seg.crop_x <= 1920 - 1080 for seg in segments)


def test_interp_filters_modes() -> None:
    assert interp_filters("none", "live") == ()
    assert "minterpolate=fps=60" in interp_filters("minterpolate", "live")[0]
    assert interp_filters("minterpolate", "anime")[0] == "mpdecimate"


def test_interp_rife_raises_cleanly_when_missing(monkeypatch) -> None:
    import tuff_edit.edit as edit

    monkeypatch.setattr(edit.shutil, "which", lambda name: None)
    with pytest.raises(BuildError, match="rife-ncnn-vulkan"):
        interp_filters("rife", "live")


def test_interp_unknown_mode_raises() -> None:
    with pytest.raises(BuildError):
        interp_filters("magic", "live")


def test_grade_defaults_follow_profile() -> None:
    assert grade_for_profile("anime") == "vivid"
    assert grade_for_profile("live") == "teal"


def test_segment_filter_contains_crop_and_interp() -> None:
    seg = Segment(0, 0.0, 30, 10.0, 1.0, 1.0, 0.05, (), 800, 560, "560", 0.05, 0.5)
    vf = segment_filter(seg, 30, "minterpolate", "anime")
    assert "mpdecimate" in vf
    assert "crop=800:800:560:(ih-800)/2" in vf
    assert "zoompan" in vf


def test_hook_filter_uses_pan_expression() -> None:
    vf = hook_filter(30, 800, "'if(lt(t,1),1,2)'", 30)
    assert "crop=800:800:'if(lt(t,1),1,2)':(ih-800)/2" in vf


def test_manifest_from_plan_records_segments() -> None:
    recipe = make_recipe([1.0, 2.0], 3.0)
    plan = build_plan(
        recipe,
        make_index([10.0, 100.0, 200.0]),
        make_hook(),
        1.0,
        560,
        800,
        1920,
        30,
    )
    manifest = manifest_from_plan(plan)
    assert manifest.hook_len == 1.0
    assert len(manifest.segments) == 3
    assert manifest.final == 4.0
    assert isinstance(plan, Plan)
