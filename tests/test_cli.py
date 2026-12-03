import argparse
from pathlib import Path

import pytest

from tuff_edit.asr import Segment, Transcript
from tuff_edit.cli import _hook, build_parser, main
from tuff_edit.media import write_json_atomic
from tuff_edit.models import BuildError

PRESET = Path(__file__).resolve().parents[1] / "presets" / "example_speech_hook.json"


def hook_args(**overrides) -> argparse.Namespace:
    base = {
        "hook_blocks_json": None,
        "hook_start": None,
        "hook_end": None,
        "hook_query": None,
        "hook_gap": 0.12,
        "transcript": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_parser_exposes_all_subcommands() -> None:
    args = build_parser().parse_args(["build", "in.mp4"])
    assert args.cmd == "build"
    assert args.profile == "live"
    assert args.interp == "none"


def test_parser_rejects_unknown_subcommand() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["nope"])


def test_help_exits_cleanly(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "extract-recipe" in capsys.readouterr().out


def test_hook_from_preset_json() -> None:
    hook = _hook(hook_args(hook_blocks_json=PRESET))
    assert hook.duration == 6.91
    assert len(hook.blocks) == 4


def test_hook_from_transcript_window(tmp_path: Path) -> None:
    transcript = Transcript(
        "x", "m", "en", 20.0, (Segment(1.0, 2.0, "opening line"), Segment(2.0, 3.0, "second"))
    )
    path = tmp_path / "t.json"
    write_json_atomic(path, transcript.to_dict())
    hook = _hook(hook_args(hook_start=1.0, hook_end=3.0, transcript=path, hook_query="opening"))
    assert len(hook.cues) == 1
    assert hook.cues[0].text == "opening line"


def test_hook_requires_a_configuration() -> None:
    with pytest.raises(BuildError, match="hook-blocks-json"):
        _hook(hook_args())
    with pytest.raises(BuildError, match="transcript"):
        _hook(hook_args(hook_start=1.0, hook_end=2.0))


def test_audit_help_uses_its_own_parser(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["audit", "--help"])
    assert exc.value.code == 0
    assert "strips" in capsys.readouterr().out


def test_audit_scratch_defaults_to_env(monkeypatch) -> None:
    from tuff_edit.audit import default_scratch

    monkeypatch.setenv("TUFF_SCRATCH", "/tmp/tuff_scratch")
    assert default_scratch() == Path("/tmp/tuff_scratch")
