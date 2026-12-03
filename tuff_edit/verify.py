"""Probe, decode-check, measure and verify a rendered edit."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from tuff_edit.asr import Transcript, load_transcript
from tuff_edit.edit import REQUIRED_MOVIE_GAP
from tuff_edit.hook import Hook
from tuff_edit.manifest import ManifestError, RenderManifest, manifest_from_dict
from tuff_edit.media import decode_audio, ffprobe, load_recipe, read_json, run, write_json_atomic
from tuff_edit.metrics import analyze_video, comparison_rows, print_table
from tuff_edit.selection import thresholds_for
from tuff_edit.signals import frame_signature, signature_similarity
from tuff_edit.subject import detect_subject, load_detector

RENDER_FRAMES = 8
FRAME_STEP = 1.45
SQUARE_FACE = 400


def decode_check(path: Path, timeout: float = 300) -> None:
    proc = run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
        timeout=timeout,
    )
    if proc.stderr.strip():
        raise RuntimeError(f"decode emitted errors: {proc.stderr.decode('utf-8', 'replace')[:500]}")


def extract_frames(path: Path, times: list[float], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("frame_*.png"):
        stale.unlink()
    made: list[Path] = []
    for idx, t in enumerate(times):
        dest = out_dir / f"frame_{idx:02d}_{t:05.2f}s.png"
        run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{t:.3f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                str(dest),
                "-y",
            ],
            timeout=60,
        )
        if not dest.is_file() or dest.stat().st_size < 2000:
            raise RuntimeError(f"frame extraction failed at {t:.2f}s")
        made.append(dest)
    return made


def check_selection(
    manifest: RenderManifest,
    min_gap: float = REQUIRED_MOVIE_GAP,
    min_face_frac: float = 0.60,
) -> dict[str, object]:
    """Hard requirements: unique clips and >=45s of movie time between cuts."""
    starts = [seg.source_start for seg in manifest.segments]
    if len(set(starts)) != len(starts):
        raise ManifestError("a source shot was reused")
    gaps = [abs(a - b) for a, b in itertools.combinations(starts, 2)]
    if gaps and min(gaps) < min_gap:
        raise ManifestError(f"two shots are only {min(gaps):.1f}s apart")
    weak = [seg.index for seg in manifest.segments if seg.face_frac < min_face_frac]
    if weak:
        raise ManifestError(f"shots without face framing: {weak}")
    return {
        "unique_shots": True,
        "min_gap_45": True,
        "min_movie_gap": round(min(gaps), 1) if gaps else 0.0,
        "face_framing": True,
    }


def max_pair_similarity(signatures: Sequence[Sequence[float]]) -> float:
    if len(signatures) < 2:
        return 0.0
    sims = [signature_similarity(a, b) for a, b in itertools.combinations(signatures, 2) if a and b]
    return max(sims) if sims else 0.0


def frame_picks(hook: Hook | None, hook_len: float, duration: float, fps: int) -> list[float]:
    picks: list[float] = []
    if hook is not None and hook.cues:
        peak = hook.cues[-1]
        picks.append(round((peak.start + peak.end) / 2.0, 3))
    else:
        picks.append(round(hook_len * 0.55, 3))
    picks.extend(round(hook_len + 0.40 + i * FRAME_STEP, 3) for i in range(RENDER_FRAMES))
    return [t for t in picks if 0.1 < t < duration - 0.15]


def bright_fraction(frame: np.ndarray) -> float:
    lower = frame[frame.shape[0] // 2 :]
    white = np.all(lower > 200, axis=2)
    return float(np.count_nonzero(white) / white.size)


def gray_signature(frame: np.ndarray) -> tuple[float, ...]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return frame_signature(gray)


def centered_faces(frames: Sequence[np.ndarray], profile: str = "live") -> tuple[float, float]:
    """Square frames are detected square; never squash 1080x1080 to 640x266."""
    if not frames:
        return 0.0, 1.0
    detector = None if profile == "anime" else load_detector(SQUARE_FACE, SQUARE_FACE)
    small = np.stack([cv2.resize(f, (SQUARE_FACE, SQUARE_FACE)) for f in frames])
    subject = (
        detect_subject(small, detector)
        if profile == "live"
        else detect_subject(small, detector, profile=profile)
    )
    if subject.face_frac <= 0.0:
        return 0.0, 1.0
    return subject.face_frac, abs(subject.x - 0.5)


def audio_drop_ratio(path: Path, hook_len: float) -> float:
    signal = decode_audio(path, 16000)
    if len(signal) < 16000 * (hook_len + 1.0):
        return 0.0
    before = signal[int((hook_len - 0.35) * 16000) : int((hook_len - 0.05) * 16000)]
    after = signal[int((hook_len + 0.05) * 16000) : int((hook_len + 1.5) * 16000)]
    quiet = np.sqrt(np.mean(before**2)) + 1e-6
    return float(np.sqrt(np.mean(after**2)) / quiet)


def drop_has_no_speech(body_asr: Transcript) -> bool:
    return not body_asr.has_speech()


def _checks(
    probe,
    manifest: RenderManifest,
    out,
    selection: dict[str, object],
    subtitle_t: float,
    drop_faces: float,
    off_centre: float,
    drop_ratio: float,
    made: list[Path],
    source_sim: float,
    render_sim: float,
    body_asr: Transcript | None,
    profile: str = "live",
) -> dict[str, bool]:
    min_faces = 0.0 if profile == "anime" else 0.5
    max_off = 0.35 if profile == "anime" else 0.30
    return {
        "decodes": True,
        "duration_close": abs(probe.duration - manifest.final) <= 0.30,
        "fps_ok": probe.fps >= 29.0,
        "resolution_ok": (probe.width, probe.height) == (1080, 1080),
        "sync_80ms": out.sync.pct_80ms >= 70.0,
        "median_beat_err": out.sync.med_err_ms <= 60.0,
        "ramp_ratio_6x": out.metrics.ramp_ratio >= 6.0,
        "slow_hold": out.metrics.slow_pct >= 10.0,
        "flashes": out.metrics.flashes >= 2,
        "subtitle_visible": subtitle_t >= 0.0005,
        "drop_faces": drop_faces >= min_faces,
        "centered": off_centre <= max_off,
        "audio_drop": drop_ratio >= 1.5,
        "frames": len(made) >= RENDER_FRAMES,
        "unique_shots": bool(selection["unique_shots"]),
        "min_gap_45": bool(selection["min_gap_45"]),
        "face_framing": bool(selection["face_framing"]),
        "no_foreign_speech": body_asr is None or drop_has_no_speech(body_asr),
        "visual_unique_source": source_sim <= 0.92,
        "visual_unique_frames": render_sim <= 0.95,
    }


def verify(
    render: Path,
    ref_path: Path,
    recipe_path: Path,
    manifest_path: Path,
    frames_dir: Path,
    asr_path: Path | None,
    fps: int,
    hook: Hook | None = None,
    profile: str = "live",
) -> dict[str, object]:
    probe = ffprobe(render)
    decode_check(render)
    recipe = load_recipe(recipe_path)
    manifest = manifest_from_dict(read_json(manifest_path))
    body_asr = load_transcript(asr_path) if asr_path is not None else None
    selection = check_selection(manifest, min_face_frac=thresholds_for(profile).min_face_frac)
    planned = (manifest.hook_len, *(manifest.hook_len + c for c in recipe.cuts))
    out = analyze_video(render, planned_cuts=planned)
    rows = comparison_rows(analyze_video(ref_path), out)
    print_table(rows, "reference", "render")
    times = frame_picks(hook, manifest.hook_len, out.duration, fps)
    made = extract_frames(render, times, frames_dir)
    images = [cv2.imread(str(path)) for path in made]
    if any(image is None for image in images):
        raise RuntimeError("a sampled frame could not be read back")
    subtitle_t = bright_fraction(images[0])
    drop_faces, off_centre = centered_faces(images[1:], profile=profile)
    drop_ratio = audio_drop_ratio(render, manifest.hook_len)
    rendered_sig = [gray_signature(img) for img in images]
    source_sim = max_pair_similarity([seg.signature for seg in manifest.segments])
    render_sim = max_pair_similarity(rendered_sig)
    print(f"subtitle white pixels: {subtitle_t:.4f}")
    print(
        f"drop-face share: {drop_faces:.2f}   off-centre: {off_centre:.2f}   "
        f"audio drop ratio: {drop_ratio:.2f}"
    )
    print(f"pair similarity: source {source_sim:.3f} frames {render_sim:.3f}")
    checks = _checks(
        probe,
        manifest,
        out,
        selection,
        subtitle_t,
        drop_faces,
        off_centre,
        drop_ratio,
        made,
        source_sim,
        render_sim,
        body_asr,
        profile=profile,
    )
    report: dict[str, object] = {
        "render": asdict(out),
        "comparison": rows,
        "manifest": manifest_path.name,
        "selection": selection,
        "subtitle_bright_fraction": subtitle_t,
        "drop_face_share": drop_faces,
        "off_centre": off_centre,
        "audio_drop_ratio": drop_ratio,
        "max_source_similarity": source_sim,
        "max_frame_similarity": render_sim,
        "checks": checks,
        "frames": [str(p) for p in made],
    }
    write_json_atomic(frames_dir.parent / "verification.json", report)
    bad = [name for name, ok in checks.items() if not ok]
    if bad:
        raise RuntimeError(f"verification failed: {', '.join(bad)}")
    print(f"frames: {len(made)} -> {frames_dir}")
    print("verification: PASS")
    return report
