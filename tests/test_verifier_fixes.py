from __future__ import annotations

from pathlib import Path

import pytest

from tuff_edit.asr import Segment, Transcript
from tuff_edit.cli import main
from tuff_edit.edit import build_plan
from tuff_edit.hook import CueSpec, SpeechBlock, plan_hook_blocks
from tuff_edit.manifest import ManifestError, RenderManifest, SegmentRecord, manifest_from_dict
from tuff_edit.metrics import Analysis
from tuff_edit.models import (
    BuildError,
    Candidate,
    Drop,
    Probe,
    Recipe,
    RecipeStats,
    Shot,
    SourceIndex,
    TuffError,
)
from tuff_edit.render import grade_filter
from tuff_edit.signals import BeatSync, VideoMetrics
from tuff_edit.subject import MODEL_ENV, SubjectError, load_detector
from tuff_edit.verify import _checks, check_selection


def _sig(seed: float) -> tuple[float, ...]:
    return tuple(round((seed + (i % 8) * 0.09) % 1.0, 4) for i in range(64))


def _make_plan(grade: str = "teal"):
    recipe = Recipe(
        name="ref",
        source="ref.mp4",
        audio="ref.m4a",
        duration=3.0,
        fps=30.0,
        width=1080,
        height=1080,
        cuts=(1.0, 2.0),
        onsets=(1.0, 2.0),
        drops=(Drop(1.0, 4.0),),
        flash_times=(1.0,),
        shots=(
            Shot(0, 0.0, 1.0, 0.03, 0.3, 0.04),
            Shot(1, 1.0, 2.0, 0.04, 0.4, 0.05),
            Shot(2, 2.0, 3.0, 0.05, 0.5, 0.06),
        ),
        stats=RecipeStats(6.5, 15.0, 2, 0.4),
    )
    index = SourceIndex(
        source="src.mp4",
        body_start=0.0,
        body_end=600.0,
        candidates=tuple(
            Candidate(
                start=t,
                max_len=2.6,
                motion=0.04,
                luminance=0.35,
                contrast=0.05,
                score=1.5,
                subject_x=0.5,
                face_frac=1.0,
                face_area=0.08,
                key_weight=0.5,
                signature=_sig(0.1 + i * 0.3),
            )
            for i, t in enumerate((10.0, 120.0, 260.0))
        ),
    )
    hook = plan_hook_blocks((SpeechBlock(10.0, 12.0, (CueSpec(0.0, 2.0, "hold"),)),))
    return build_plan(recipe, index, hook, 2.0, 420, 1080, 1920, 30, grade=grade)


def _make_analysis(
    *,
    pct_80ms: float = 82.0,
    med_err_ms: float = 20.0,
    ramp_ratio: float = 7.0,
    slow_pct: float = 15.0,
    flashes: int = 3,
) -> Analysis:
    return Analysis(
        path="render.mp4",
        duration=5.0,
        fps=30.0,
        width=1080,
        height=1080,
        cuts=(2.0, 3.0, 4.0),
        detected_cuts=3,
        cuts_per_s=0.6,
        med_shot=1.0,
        min_shot=1.0,
        onsets=6,
        sync=BeatSync(med_err_ms=med_err_ms, pct_50ms=75.0, pct_80ms=pct_80ms),
        metrics=VideoMetrics(
            p50_mot=0.01,
            p95_mot=0.07,
            ramp_ratio=ramp_ratio,
            slow_pct=slow_pct,
            flashes=flashes,
            mean_lum=0.35,
        ),
        flashes=(2.0, 3.0),
    )


def _make_manifest(*, face_frac: float = 0.8) -> RenderManifest:
    return RenderManifest(
        hook_start=10.0,
        hook_end=12.0,
        hook_len=2.0,
        final=5.0,
        fps=30,
        segments=(
            SegmentRecord(
                index=0,
                source_start=100.0,
                frames=30,
                duration=1.0,
                face_frac=face_frac,
                signature=_sig(0.1),
                crop_x=420,
            ),
        ),
    )


def test_missing_yunet_model_and_bad_manifest_surface_as_tuff_errors(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.setenv(MODEL_ENV, str(tmp_path / "missing_yunet.onnx"))
    with pytest.raises(SubjectError) as subj_exc:
        load_detector()
    assert isinstance(subj_exc.value, TuffError)

    with pytest.raises(ManifestError) as man_exc:
        manifest_from_dict({"segments": []})
    assert isinstance(man_exc.value, TuffError)

    # CLI catches TuffError subclasses uniformly and exits with status 2.
    bad_manifest = tmp_path / "manifest.json"
    bad_manifest.write_text('{"segments": []}', encoding="utf-8")
    code = main(["build", str(tmp_path / "missing.mp4"), "--recipe", str(bad_manifest)])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_grade_filter_escapes_delimiters_and_rejects_unknown_grade() -> None:
    plan = _make_plan(grade="teal")
    ass = Path("/tmp/dir with space:colon'quote/hook.ass")
    flt = grade_filter(plan, ass, 30)
    assert "ass='/tmp/dir with space\\:colon\\'quote/hook.ass'" in flt
    assert "between(t,2.000,2.067)" in flt
    assert "between(t,3.000,3.067)" in flt

    bad_plan = _make_plan(grade="sepia")
    with pytest.raises(BuildError, match="unknown grade"):
        grade_filter(bad_plan, ass, 30)


def test_verify_profile_and_content_boundaries() -> None:
    probe = Probe(
        duration=5.0,
        fps=30.0,
        width=1080,
        height=1080,
        bitrate_kbps=4000,
        has_audio=True,
        nb_frames=150,
        audio_channels=2,
    )
    out = _make_analysis()
    frames = [Path(f"frame_{i:02d}.png") for i in range(8)]

    anime_manifest = _make_manifest(face_frac=0.15)
    anime_sel = check_selection(anime_manifest, min_face_frac=0.10)
    anime_ok = _checks(
        probe,
        anime_manifest,
        out,
        anime_sel,
        subtitle_t=0.01,
        drop_faces=0.0,
        off_centre=0.35,
        drop_ratio=2.0,
        made=frames,
        source_sim=0.5,
        render_sim=0.5,
        body_asr=None,
        profile="anime",
    )
    assert anime_ok["drop_faces"] is True
    assert anime_ok["centered"] is True
    assert all(anime_ok.values())

    live_manifest = _make_manifest(face_frac=0.80)
    live_sel = check_selection(live_manifest, min_face_frac=0.60)
    live_fail = _checks(
        probe,
        live_manifest,
        out,
        live_sel,
        subtitle_t=0.01,
        drop_faces=0.45,
        off_centre=0.31,
        drop_ratio=2.0,
        made=frames,
        source_sim=0.95,
        render_sim=0.5,
        body_asr=Transcript("body.wav", "small.en", "en", 3.0, (Segment(0.2, 1.0, "hello"),)),
        profile="live",
    )
    assert live_fail["drop_faces"] is False
    assert live_fail["centered"] is False
    assert live_fail["visual_unique_source"] is False
    assert live_fail["no_foreign_speech"] is False
