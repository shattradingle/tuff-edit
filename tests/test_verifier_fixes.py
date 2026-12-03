from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tuff_edit.manifest import ManifestError, RenderManifest, SegmentRecord
from tuff_edit.models import TuffError
from tuff_edit.render import _escape_filter_path, grade_filter
from tuff_edit.subject import SubjectError
from tuff_edit.verify import _checks, check_selection


def test_errors_inherit_from_tuff_error() -> None:
    assert issubclass(SubjectError, TuffError)
    assert issubclass(ManifestError, TuffError)


def test_grade_filter_escapes_colon_and_spaces_in_ass_path() -> None:
    plan = SimpleNamespace(grade="teal", hook_len=2.0, majors=(), final=5.0)
    ass = Path("/tmp/dir with space:colon/hook.ass")
    flt = grade_filter(plan, ass, 30)
    assert _escape_filter_path(ass) == "'/tmp/dir with space\\:colon/hook.ass'"
    assert "ass='/tmp/dir with space\\:colon/hook.ass'" in flt


def test_verify_supports_anime_profile_without_face_hard_fail() -> None:
    seg = SegmentRecord(
        index=0, source_start=100.0, frames=30, duration=1.0, face_frac=0.15, signature=(), crop_x=0
    )
    manifest = RenderManifest(
        hook_start=0.0, hook_end=2.0, hook_len=2.0, final=5.0, fps=30, segments=(seg,)
    )
    res = check_selection(manifest, min_face_frac=0.10)
    assert res["face_framing"] is True
    probe = SimpleNamespace(duration=5.0, fps=30.0, width=1080, height=1080)
    out = SimpleNamespace(
        sync=SimpleNamespace(pct_80ms=80.0, med_err_ms=20.0),
        metrics=SimpleNamespace(ramp_ratio=7.0, slow_pct=15.0, flashes=3),
    )
    checks = _checks(
        probe,
        manifest,
        out,
        res,
        0.01,
        0.0,
        0.2,
        2.0,
        [Path("a")] * 8,
        0.5,
        0.5,
        None,
        profile="anime",
    )
    assert checks["drop_faces"] is True
    assert checks["centered"] is True
