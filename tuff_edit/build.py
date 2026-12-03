"""Build orchestration: spliced hook, speech-free body, render and manifest."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tuff_edit.asr import Transcript, load_model, load_transcript, transcribe_file, write_transcript
from tuff_edit.audio_hook import (
    concat_audio,
    ensure_instrumental,
    normalize_peak,
    read_wav_mono,
    write_wav_atomic,
)
from tuff_edit.edit import (
    Plan,
    build_plan,
    hook_filter,
    manifest_from_plan,
    segment_filter,
)
from tuff_edit.hook import Hook, hook_video_spans, write_ass_atomic
from tuff_edit.hook_audio import hook_audio
from tuff_edit.manifest import manifest_to_dict
from tuff_edit.media import (
    decode_audio,
    decode_bgr,
    ffprobe,
    run,
    write_json_atomic,
)
from tuff_edit.models import (
    BuildError,
    Recipe,
    SelectThresholds,
    SourceIndex,
)
from tuff_edit.render import assemble, render_video
from tuff_edit.subject import (
    Subject,
    SubjectError,
    crop_offset,
    detect_subject,
    load_detector,
    pan_crop_expr,
    track_subject_trajectory,
)

SAMPLE_RATE = 48000
HOOK_SAMPLE_FPS = 8.0
MIN_CROP = 320


@dataclass(frozen=True)
class BuildConfig:
    source: Path
    recipe: Recipe
    index: SourceIndex
    hook: Hook
    out: Path
    fps: int = 30
    profile: str = "live"
    grade: str | None = None
    interp: str = "none"
    asr_path: Path | None = None
    asr_model: str = "small.en"
    asr_cache: str | None = None
    thresholds: SelectThresholds | None = None
    exclude: tuple[tuple[float, float], ...] = ()


def _fit(signal: np.ndarray, samples: int) -> np.ndarray:
    if len(signal) == 0:
        raise BuildError("empty audio")
    if len(signal) >= samples:
        return signal[:samples].astype(np.float32)
    return np.pad(signal, (0, samples - len(signal))).astype(np.float32)


def ensure_trim(reference: Path, dest: Path, start: float, duration: float) -> Path:
    """Cache a speech-free reference tail as a recipe input."""
    if dest.is_file() and dest.stat().st_size > 50_000:
        return dest
    if not reference.is_file():
        raise BuildError(f"reference track missing: {reference}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(reference),
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(dest),
        ],
        timeout=180,
    )
    if not dest.is_file() or dest.stat().st_size < 10_000:
        raise BuildError("could not isolate the reference drop")
    return dest


def ensure_body_transcript(
    audio: Path, dest: Path, model_name: str = "small.en", cache: str | None = None
) -> Transcript:
    """ASR proof that the drop has no foreign movie dialogue."""
    if dest.is_file():
        return load_transcript(dest)
    model = load_model(model_name, download_root=cache)
    transcript = transcribe_file(
        audio, model, model_name, language="en", vad_filter=True, beam_size=1
    )
    write_transcript(dest, transcript)
    return transcript


def build_audio(
    source: Path,
    plan: Plan,
    body_asr: Transcript | None,
    dest: Path,
    scratch: Path,
    channels: int,
) -> Path:
    if body_asr is not None:
        ensure_instrumental(body_asr.text)
    else:
        logging.warning("body ASR guard skipped: no --asr transcript supplied")
    hook_path = hook_audio(source, plan.hook, scratch / "hook.wav", channels)
    hook_signal = _fit(read_wav_mono(hook_path), round(plan.hook_len * SAMPLE_RATE))
    body = decode_audio(Path(plan.recipe.audio), SAMPLE_RATE)
    if len(body) < SAMPLE_RATE:
        raise BuildError(f"body audio too short: {len(body)} samples")
    body = normalize_peak(body, 0.95)
    write_wav_atomic(dest, concat_audio([hook_signal, body]), SAMPLE_RATE)
    return dest


def _hook_detector(profile: str):
    try:
        return load_detector()
    except SubjectError:
        if profile != "anime":
            raise
        logging.warning("YuNet unavailable; hook tracking uses anime saliency")
        return None


def _hook_subject(source: Path, hook: Hook, profile: str) -> Subject:
    detector = _hook_detector(profile)
    frames = decode_bgr(source, hook.start, hook.duration, fps=4.0, timeout=120)
    subject = detect_subject(frames, detector, profile=profile)
    if profile == "live" and subject.face_frac < 0.5:
        raise BuildError(f"hook window has no steady face (frac={subject.face_frac})")
    return subject


def prepare_plan(source: Path, config: BuildConfig) -> Plan:
    probe = ffprobe(source)
    crop_size = min(probe.width, probe.height)
    if crop_size < MIN_CROP:
        raise BuildError(f"source {probe.width}x{probe.height} is too small for a square crop")
    if Path(config.index.source).resolve() != source.resolve():
        raise BuildError(f"index was built for {config.index.source}, not {source}")
    subject = _hook_subject(source, config.hook, config.profile)
    hook_frames = round(config.hook.duration * config.fps)
    hook_len = hook_frames / config.fps
    return build_plan(
        config.recipe,
        config.index,
        config.hook,
        hook_len,
        crop_offset(subject.x, probe.width, crop_size),
        crop_size,
        probe.width,
        config.fps,
        profile=config.profile,
        grade=config.grade,
        interp=config.interp,
        thresholds=config.thresholds,
        exclude=config.exclude,
    )


def render_hook(source: Path, plan: Plan, scratch: Path, frame_w: int) -> list[Path]:
    """Splice per SpeechBlock so video stays locked to hook_audio's edit gaps."""
    detector = _hook_detector(plan.profile)
    paths: list[Path] = []
    for index, (start, duration, frames) in enumerate(hook_video_spans(plan.hook, plan.fps)):
        frames_bgr = decode_bgr(source, start, duration, fps=HOOK_SAMPLE_FPS, timeout=120)
        trajectory = track_subject_trajectory(frames_bgr, detector, profile=plan.profile)
        pan_expr = pan_crop_expr(trajectory, frame_w, plan.crop_size, HOOK_SAMPLE_FPS)
        dest = scratch / f"seg_hook_{index:03d}.mp4"
        render_video(
            source,
            dest,
            start,
            frames / plan.fps,
            frames,
            hook_filter(frames, plan.crop_size, pan_expr, plan.fps),
            plan.fps,
        )
        paths.append(dest)
    return paths


def render_body(source: Path, plan: Plan, scratch: Path) -> list[Path]:
    paths: list[Path] = []
    for i, seg in enumerate(plan.segments, start=1):
        dest = scratch / f"seg_{seg.index:03d}.mp4"
        render_video(
            source,
            dest,
            seg.source_start,
            seg.frames / plan.fps,
            seg.frames,
            segment_filter(seg, plan.fps, plan.interp, plan.profile),
            plan.fps,
        )
        paths.append(dest)
        if i % 5 == 0:
            print(f"  body {i}/{len(plan.segments)}", flush=True)
    return paths


def build_edit(config: BuildConfig) -> Path:
    probe = ffprobe(config.source)
    plan = prepare_plan(config.source, config)
    body_asr = None
    if config.asr_path is not None:
        body_asr = ensure_body_transcript(
            Path(config.recipe.audio), config.asr_path, config.asr_model, config.asr_cache
        )
    config.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tuff_edit_", dir=config.out.parent) as tmp_name:
        tmp = Path(tmp_name)
        ass_path = config.out.parent / "hook.ass"
        write_ass_atomic(ass_path, plan.hook)
        audio = build_audio(
            config.source,
            plan,
            body_asr,
            tmp / "audio.wav",
            tmp,
            probe.audio_channels,
        )
        paths = render_hook(config.source, plan, tmp, probe.width)
        paths.extend(render_body(config.source, plan, tmp))
        assemble(tmp, plan, paths, audio, ass_path, config.out, config.fps)
        manifest = manifest_from_plan(plan)
        write_json_atomic(config.out.parent / "manifest.json", manifest_to_dict(manifest))
    return config.out
