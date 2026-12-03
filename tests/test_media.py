import json

import pytest

from tuff_edit.media import clean_cuts, parse_probe, parse_scene_log, read_json, write_json_atomic
from tuff_edit.models import MediaError, TuffError


def probe_payload() -> dict:
    return {
        "format": {"duration": "10.5", "bit_rate": "2000000"},
        "streams": [
            {
                "codec_type": "video",
                "r_frame_rate": "24000/1001",
                "width": 1920,
                "height": 800,
                "nb_frames": "252",
            },
            {"codec_type": "audio", "channels": 6},
        ],
    }


def test_parse_probe_valid() -> None:
    probe = parse_probe(probe_payload())
    assert round(probe.fps, 2) == 23.98
    assert probe.has_audio is True
    assert probe.nb_frames == 252
    assert probe.audio_channels == 6


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"streams": []},
        {"streams": "bad", "format": {}},
        {"streams": [{"codec_type": "audio"}], "format": {"duration": "1"}},
        {"streams": [{"codec_type": "video"}], "format": {"duration": "1"}},
        {
            "streams": [{"codec_type": "video", "r_frame_rate": "0/0", "width": 1, "height": 1}],
            "format": {"duration": "1"},
        },
    ],
)
def test_parse_probe_rejects_bad_payloads(data) -> None:
    with pytest.raises(MediaError):
        parse_probe(data)


def test_parse_probe_defaults_audio_channels_to_zero() -> None:
    payload = probe_payload()
    payload["streams"] = [payload["streams"][0]]
    assert parse_probe(payload).audio_channels == 0


def test_scene_log_ignores_noise() -> None:
    log = "frame=1 pts_time:1.23\nnoise pts_time:bad\nframe=2 pts_time:4.5\n"
    assert parse_scene_log(log) == [1.23, 4.5]


def test_clean_cuts_merges_double_hits() -> None:
    assert clean_cuts([1.0, 1.05, 1.3, 2.0]) == [1.0, 1.3, 2.0]


def test_clean_cuts_tolerates_unsorted_input() -> None:
    assert clean_cuts([2.0, 1.0, 1.05]) == [1.0, 2.0]


def test_atomic_write_keeps_old_file_on_failure(tmp_path) -> None:
    target = tmp_path / "state.json"
    write_json_atomic(target, {"ok": 1})
    with pytest.raises(TypeError):
        write_json_atomic(target, {"bad": {1, 2}})
    assert json.loads(target.read_text()) == {"ok": 1}
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_replaces_cleanly(tmp_path) -> None:
    target = tmp_path / "state.json"
    write_json_atomic(target, {"ok": 1})
    write_json_atomic(target, {"ok": 2})
    assert json.loads(target.read_text()) == {"ok": 2}
    assert not list(tmp_path.glob("*.tmp"))


def test_read_json_malformed_raises(tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(TuffError):
        read_json(bad)
    with pytest.raises(TuffError):
        read_json(tmp_path / "missing.json")
