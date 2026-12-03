import numpy as np
import pytest

from tuff_edit.audio_hook import (
    HookError,
    concat_audio,
    ensure_instrumental,
    impact,
    mix_intro,
    normalize_peak,
    read_wav_mono,
    riser,
    voice_pan_filter,
    write_wav_atomic,
)


def test_ensure_instrumental_accepts_no_words() -> None:
    assert ensure_instrumental("") is None
    assert ensure_instrumental("  ...  ") is None


def test_ensure_instrumental_rejects_any_speech() -> None:
    with pytest.raises(HookError):
        ensure_instrumental("hello")
    with pytest.raises(HookError):
        ensure_instrumental("...music... vocal")


def test_write_wav_rejects_empty_signal(tmp_path) -> None:
    with pytest.raises(HookError):
        write_wav_atomic(tmp_path / "x.wav", np.zeros(0, dtype=np.float32))


def test_normalize_rejects_silence() -> None:
    with pytest.raises(HookError):
        normalize_peak(np.zeros(256, dtype=np.float32))


def test_normalize_rejects_bad_peak() -> None:
    with pytest.raises(ValueError):
        normalize_peak(np.ones(16, dtype=np.float32), peak=1.5)


def test_concat_rejects_empty_part() -> None:
    good = np.ones(16, dtype=np.float32)
    with pytest.raises(HookError):
        concat_audio([good, np.zeros(0, dtype=np.float32)])


def test_concat_rejects_no_parts() -> None:
    with pytest.raises(HookError):
        concat_audio([])


def test_wav_roundtrip_preserves_length(tmp_path) -> None:
    signal = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
    path = tmp_path / "a.wav"
    write_wav_atomic(path, signal)
    back = read_wav_mono(path)
    assert len(back) == len(signal)
    assert float(back[500]) == pytest.approx(float(signal[500]), abs=1e-3)


def test_read_wav_rejects_empty_file(tmp_path) -> None:
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")
    with pytest.raises(HookError):
        read_wav_mono(path)


@pytest.mark.parametrize(
    ("channels", "expected"),
    [
        (6, "pan=mono|c0=0.9*c2+0.15*c0+0.15*c1,highpass=f=85"),
        (2, "pan=mono|c0=0.5*c0+0.5*c1,highpass=f=85"),
        (1, "anull"),
        (0, "anull"),
    ],
)
def test_voice_pan_filter_is_channel_safe(channels: int, expected: str) -> None:
    assert voice_pan_filter(channels) == expected


def test_riser_rejects_short_duration() -> None:
    with pytest.raises(ValueError):
        riser(0.01)


def test_riser_and_impact_have_expected_lengths() -> None:
    assert len(riser(0.5)) == 24000
    assert len(impact()) == 11520


def test_mix_intro_rejects_short_voice() -> None:
    with pytest.raises(HookError):
        mix_intro(np.zeros(1000, dtype=np.float32))


def test_mix_intro_normalises_a_voice() -> None:
    voice = np.sin(np.linspace(0.0, 200.0, 48000)).astype(np.float32)
    mixed = mix_intro(voice)
    assert len(mixed) == len(voice)
    assert float(np.max(np.abs(mixed))) == pytest.approx(0.96, abs=1e-3)
