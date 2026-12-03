import json
from pathlib import Path

import numpy as np
import pytest

from tuff_edit.asr import Segment, Transcript
from tuff_edit.hook import (
    Cue,
    CueSpec,
    Hook,
    HookError,
    SpeechBlock,
    _ass_text,
    _ass_time,
    ass_document,
    blocks_from_dict,
    blocks_from_transcript,
    hook_video_bounds,
    hook_video_spans,
    plan_hook,
    plan_hook_blocks,
)
from tuff_edit.hook_audio import _exact

PRESET = Path(__file__).resolve().parents[1] / "presets" / "example_speech_hook.json"


def make_transcript(*pairs, duration: float = 10.0) -> Transcript:
    return Transcript(
        source="x",
        model="m",
        language="en",
        duration=duration,
        segments=tuple(Segment(start=a, end=b, text=t) for a, b, t in pairs),
    )


def preset_blocks() -> tuple[SpeechBlock, ...]:
    return blocks_from_dict(json.loads(PRESET.read_text(encoding="utf-8")))


def preset_hook() -> Hook:
    return plan_hook_blocks(preset_blocks())


def test_cue_duration_is_end_minus_start() -> None:
    assert Cue(1.0, 2.5, "x").duration == 1.5


def test_plan_hook_clips_cues_to_window() -> None:
    transcript = make_transcript((1.0, 2.0, "hello there"), (2.0, 4.0, "general"))
    hook = plan_hook(transcript, 1.5, 3.0)
    assert hook.cues[0].start == 0.0
    assert hook.cues[0].end == 0.5
    assert hook.cues[1].end == 1.5
    assert hook.subtitle == "hello there general"


def test_plan_hook_rejects_empty_window() -> None:
    with pytest.raises(HookError):
        plan_hook(make_transcript((2.0, 3.0, "x")), 4.0, 5.0)


def test_plan_hook_strips_leading_silence_by_splicing() -> None:
    hook = plan_hook(make_transcript((1.0, 2.0, "x")), 0.0, 2.0)
    assert hook.cues[0].start == 0.0
    assert hook.start == 1.0


@pytest.mark.parametrize("start,end", [(3.0, 2.0), (-0.5, 1.0), (1.0, 1.0)])
def test_plan_hook_rejects_bad_range(start: float, end: float) -> None:
    with pytest.raises(HookError):
        plan_hook(make_transcript((1.0, 2.0, "x")), start, end)


def test_plan_hook_rejects_past_transcript() -> None:
    with pytest.raises(HookError):
        plan_hook(make_transcript((0.0, 2.0, "x"), duration=3.0), 0.0, 9.0)


def test_plan_hook_rejects_window_shorter_than_a_line() -> None:
    with pytest.raises(HookError):
        plan_hook(make_transcript((0.0, 2.0, "x")), 0.0, 0.5)


def test_preset_hook_strips_dead_air_and_marks_peak() -> None:
    hook = preset_hook()
    assert hook.duration == 6.91
    assert len(hook.cues) == 4
    assert hook.cues[0].start == 0.0
    assert [round(c.start, 2) for c in hook.cues] == [0.0, 1.37, 2.89, 4.51]
    assert hook.cues[-1].text.endswith("!") and "wait for the cut" in hook.cues[-1].text
    assert hook.end - hook.start > 8.0


@pytest.mark.parametrize(
    "blocks, gap",
    [
        ((), 0.12),
        ((SpeechBlock(1.0, 1.0, (CueSpec(0.0, 1.0, "x"),)),), 0.12),
        ((SpeechBlock(1.0, 2.0, (CueSpec(1.5, 1.0, "x"),)),), 0.12),
        ((SpeechBlock(1.0, 2.0, (CueSpec(0.0, 1.0, "  "),)),), 0.12),
        ((SpeechBlock(1.0, 2.0, ()),), 0.12),
    ],
)
def test_plan_hook_blocks_rejects_bad_blocks(blocks, gap) -> None:
    with pytest.raises(HookError):
        plan_hook_blocks(blocks, gap)


def test_plan_hook_blocks_rejects_negative_gap() -> None:
    with pytest.raises(HookError):
        plan_hook_blocks(preset_blocks(), gap=-0.01)


def test_plan_hook_blocks_retimes_each_block_to_the_splice() -> None:
    blocks = (
        SpeechBlock(10.0, 11.0, (CueSpec(0.0, 0.4, "a"), CueSpec(0.4, 0.6, "b"))),
        SpeechBlock(20.0, 20.5, (CueSpec(0.0, 0.5, "c", True),)),
    )
    hook = plan_hook_blocks(blocks, gap=0.25)
    assert hook.duration == 1.75
    assert [(c.start, c.end) for c in hook.cues] == [(0.0, 0.4), (0.4, 1.0), (1.25, 1.75)]


def test_blocks_from_transcript_marks_the_last_cue_peak() -> None:
    transcript = make_transcript((10.0, 11.0, "first"), (11.2, 12.0, "second"))
    blocks = blocks_from_transcript(transcript, 10.0, 12.0)
    assert len(blocks) == 2
    assert blocks[-1].cues[0].peak is True
    assert blocks[0].cues[0].peak is False
    assert blocks[0].start == 10.0 and blocks[1].end == 12.0


def test_blocks_from_transcript_query_filters_segments() -> None:
    transcript = make_transcript((0.0, 1.0, "hello"), (1.0, 2.0, "the RULE"))
    blocks = blocks_from_transcript(transcript, 0.0, 2.0, query="rule")
    assert len(blocks) == 1
    assert blocks[0].cues[0].text == "the RULE"


def test_blocks_from_transcript_rejects_missing_window_or_query() -> None:
    transcript = make_transcript((0.0, 1.0, "hello"))
    with pytest.raises(HookError):
        blocks_from_transcript(transcript, 5.0, 6.0)
    with pytest.raises(HookError):
        blocks_from_transcript(transcript, 0.0, 1.0, query="absent")
    with pytest.raises(HookError):
        blocks_from_transcript(transcript, 2.0, 1.0)


def test_blocks_from_dict_accepts_plain_text_blocks() -> None:
    blocks = blocks_from_dict([{"start": 1.0, "end": 2.0, "text": "line"}])
    assert blocks[0].cues[0].duration == 1.0
    assert blocks[0].cues[0].text == "line"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        [],
        {"blocks": []},
        [{"start": 1.0, "end": 1.0, "text": "x"}],
        [{"start": 1.0, "end": 2.0}],
        [{"start": 1.0, "end": 2.0, "cues": []}],
        [{"start": 1.0, "end": 2.0, "cues": [{"text": ""}]}],
        [{"start": 1.0, "end": 2.0, "cues": [{"text": "x", "peak": "yes"}]}],
    ],
)
def test_blocks_from_dict_rejects_malformed(payload) -> None:
    with pytest.raises(HookError):
        blocks_from_dict(payload)


def test_hook_video_bounds_bridge_the_edit_gap() -> None:
    hook = preset_hook()
    bounds = hook_video_bounds(hook)
    assert len(bounds) == 4
    assert sum(duration for _, duration in bounds) == pytest.approx(hook.duration)
    assert bounds[0] == (120.0, 1.37)


def test_hook_video_spans_are_frame_exact() -> None:
    hook = preset_hook()
    spans = hook_video_spans(hook, 30)
    assert sum(frames for _, _, frames in spans) == 207
    assert all(frames > 0 for _, _, frames in spans)


def test_hook_video_bounds_requires_blocks() -> None:
    empty = Hook(0.0, 1.0, 1.0, 0.12, (), (), "")
    with pytest.raises(HookError):
        hook_video_bounds(empty)


def test_ass_document_scales_the_peak_cues() -> None:
    doc = ass_document(preset_hook())
    assert "PlayResX: 1080" in doc
    assert "Noto Serif" in doc
    assert "\\fs62\\b1\\blur8" in doc
    assert "\\blur5" in doc
    assert "0:00:04.51" in doc


def test_ass_document_escapes_text_and_sets_times() -> None:
    hook = plan_hook(make_transcript((0.0, 1.5, "a {b} \\ c")), 0.0, 2.0)
    doc = ass_document(hook)
    assert "0:00:00.00" in doc
    assert "0:00:01.50" in doc
    assert "(b)" in doc
    assert "\\\\" in doc


def test_ass_time_handles_hours_and_centis() -> None:
    assert _ass_time(3661.99) == "1:01:01.99"
    assert _ass_time(-1.0) == "0:00:00.00"


def test_ass_text_strips_and_escapes() -> None:
    assert _ass_text("  a\nb  ") == "a\\Nb"


def test_exact_audio_span_pads_and_trims() -> None:
    padded = _exact(np.ones(10, dtype=np.float32), 16)
    assert len(padded) == 16 and float(padded[-1]) == 0.0
    trimmed = _exact(np.arange(10, dtype=np.float32), 4)
    assert len(trimmed) == 4 and float(trimmed[-1]) == 3.0
