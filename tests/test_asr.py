import json
from pathlib import Path

import pytest

from tuff_edit.asr import (
    AsrError,
    Segment,
    Transcript,
    load_transcript,
    read_wav,
    segment_from_dict,
    splice_tail,
    transcribe_file,
    transcript_from_dict,
)
from tuff_edit.audit import search_segments


def make_transcript(*segments: tuple[float, float, str]) -> Transcript:
    return Transcript(
        source="/tmp/x.mp4",
        model="small.en",
        language="en",
        duration=10.0,
        segments=tuple(Segment(s, e, t) for s, e, t in segments),
    )


def test_segment_from_dict_rejects_missing_end() -> None:
    with pytest.raises(AsrError):
        segment_from_dict({"start": 0.0, "text": "hi"})


def test_segment_from_dict_rejects_reversed_span() -> None:
    with pytest.raises(AsrError):
        segment_from_dict({"start": 2.0, "end": 1.0, "text": "hi"})


def test_transcript_from_dict_rejects_non_list_segments() -> None:
    with pytest.raises(AsrError):
        transcript_from_dict({"source": "a", "model": "b", "segments": "nope"})


def test_transcript_from_dict_rejects_bad_item() -> None:
    with pytest.raises(AsrError):
        transcript_from_dict({"source": "a", "model": "b", "segments": [{"start": 0}]})


def test_roundtrip_preserves_segments() -> None:
    original = make_transcript((0.5, 1.25, "hello"), (2.0, 3.0, "world"))
    restored = transcript_from_dict(original.to_dict())
    assert restored.segments == original.segments
    assert restored.text == "hello world"


def test_empty_transcript_is_not_speech() -> None:
    transcript = make_transcript()
    assert not transcript.has_speech()
    assert transcript.srt() == ""


def test_srt_formats_hours_and_millis() -> None:
    transcript = make_transcript((3661.5, 3662.0, "late line"))
    assert "01:01:01,500 --> 01:01:02,000" in transcript.srt()
    assert transcript.srt().startswith("1\n")


def test_load_transcript_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(AsrError):
        load_transcript(path)


def test_load_transcript_non_object(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(AsrError):
        load_transcript(path)


def test_read_wav_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")
    with pytest.raises(AsrError):
        read_wav(path)


def test_transcribe_file_missing_source(tmp_path: Path) -> None:
    with pytest.raises(AsrError):
        transcribe_file(tmp_path / "missing.mp4", object(), "small.en")


def test_search_is_case_and_whitespace_insensitive() -> None:
    transcript = make_transcript(
        (1.0, 2.0, "I lost   EVERYTHING."),
        (5.0, 6.0, "unrelated"),
    )
    hits = search_segments(transcript, ["lost everything", "unrelated"], context=0)
    assert [s.text for s in hits["lost everything"]] == ["I lost   EVERYTHING."]
    assert hits["unrelated"][0].start == 5.0


def test_search_context_does_not_duplicate_neighbours() -> None:
    transcript = make_transcript(
        (1.0, 2.0, "first rule"),
        (2.0, 3.0, "you do not talk"),
        (3.0, 4.0, "second rule"),
    )
    hits = search_segments(transcript, ["rule"], context=1)
    starts = [s.start for s in hits["rule"]]
    assert len(starts) == len(set(starts)) == 3


def test_search_ignores_blank_terms() -> None:
    transcript = make_transcript((0.0, 1.0, "hello"))
    assert search_segments(transcript, ["  , "]) == {}


def test_extract_wav_falls_back_to_pan_on_bad_layout(tmp_path, monkeypatch) -> None:
    import tuff_edit.asr as asr

    calls: list[list[str]] = []

    def fake_run(cmd, timeout):
        calls.append(list(cmd))
        if len(calls) == 1:
            from tuff_edit.media import MediaError

            raise MediaError("swr: channel layout LFE+LFE2 not supported")

    monkeypatch.setattr(asr, "run", fake_run)
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x")
    asr.extract_wav(src, tmp_path / "out.wav", start=1.0, duration=2.0)
    assert len(calls) == 2
    assert "-ac" in calls[0]
    assert "pan=mono|c0=0.5*c0+0.5*c1" in calls[1]


def test_extract_wav_raises_when_both_attempts_fail(tmp_path, monkeypatch) -> None:
    import tuff_edit.asr as asr
    from tuff_edit.media import MediaError

    def always_fail(cmd, timeout):
        raise MediaError("ffmpeg exited 234")

    monkeypatch.setattr(asr, "run", always_fail)
    with pytest.raises(AsrError, match="pan fallback failed"):
        asr.extract_wav(tmp_path / "in.mp4", tmp_path / "out.wav")


def test_splice_tail_replaces_overlap() -> None:
    base = make_transcript((0.0, 1.0, "head"), (9.0, 10.0, "old tail"))
    tail = make_transcript((0.0, 1.0, "near edge ignored"), (8.5, 9.5, "new tail"))
    merged = splice_tail(base, tail, 5.0)
    assert [s.text for s in merged.segments] == ["head", "new tail"]


def test_splice_tail_rejects_out_of_range() -> None:
    base = make_transcript((0.0, 1.0, "x"))
    with pytest.raises(AsrError):
        splice_tail(base, base, 99.0)


def test_transcript_has_speech_threshold() -> None:
    transcript = make_transcript((0.0, 1.0, "hi"))
    assert transcript.has_speech(3) is False
    assert transcript.has_speech(2) is True
