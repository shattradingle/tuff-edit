from pathlib import Path

import pytest

from tuff_edit.media import MediaError
from tuff_edit.strips import frame_times, make_strip


def test_frame_times_are_midpoints() -> None:
    assert frame_times(4.0, 4) == (0.5, 1.5, 2.5, 3.5)


def test_frame_times_rejects_zero_duration() -> None:
    with pytest.raises(MediaError):
        frame_times(0.0, 4)


def test_frame_times_rejects_zero_count() -> None:
    with pytest.raises(MediaError):
        frame_times(4.0, 0)


def test_make_strip_missing_file(tmp_path: Path) -> None:
    with pytest.raises(MediaError):
        make_strip(tmp_path / "nope.mp4", tmp_path / "out.png")


def test_make_strip_rejects_non_video(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.mp4"
    bogus.write_bytes(b"not a video")
    with pytest.raises(MediaError):
        make_strip(bogus, tmp_path / "out.png")
