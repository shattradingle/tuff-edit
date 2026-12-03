# tuff-edit

`tuff-edit` re-cuts a source video to match the cut grid and beat timing of a reference edit using `ffmpeg` and OpenCV. Given a reference clip and a source video, it extracts shot boundaries and audio onsets, scores candidate clips with face or saliency framing, optionally splices a speech hook with burned ASS subtitles, and renders the final cut.

## Requirements

- Python 3.12+
- `ffmpeg` and `ffprobe` on `PATH`
- Optional: `faster-whisper` (`pip install -e '.[asr]'`) if you want automatic speech-hook transcription
- Optional: YuNet ONNX weights (`face_detection_yunet_2023mar.onnx`) at `~/.cache/tuff-edit/face_detection_yunet_2023mar.onnx`, or set `TUFF_YUNET_MODEL`

## Install

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
tuff-edit --help
```

## Usage

Each stage writes a JSON artifact so you can inspect or re-run downstream steps without re-indexing the source file:

```bash
# 1. Extract cut points, audio onsets, bass drops, and reference audio
tuff-edit extract-recipe reference.mp4 --out work/recipe.json

# 2. Index candidate windows from the source video
tuff-edit index source.mp4 --out work/source_index.json --profile live

# 3. Render the edit using either a transcript time range or a JSON block preset
tuff-edit build source.mp4 \
  --recipe work/recipe.json \
  --index work/source_index.json \
  --out out/edit.mp4 \
  --profile live \
  --grade teal \
  --interp none \
  --hook-blocks-json presets/example_speech_hook.json

# 4. Run post-render checks (ffprobe streams, beat sync, framing, duplicate frames)
tuff-edit verify \
  --render out/edit.mp4 \
  --ref reference.mp4 \
  --recipe work/recipe.json \
  --manifest out/manifest.json
```

To build the speech hook from a transcript instead of a preset file, pass `--transcript source.json --hook-start <sec> --hook-end <sec>` (and optionally `--exclude <start:end>` to keep specific source ranges out of the drop).

`./run.sh source.mp4 reference.mp4 out/edit.mp4` runs all four stages in sequence. It reads `TUFF_HOOK_JSON`, `TUFF_HOOK_START`, `TUFF_HOOK_END`, `TUFF_TRANSCRIPT`, `TUFF_HOOK_QUERY`, `TUFF_PROFILE`, `TUFF_GRADE`, `TUFF_INTERP`, `TUFF_WORK`, `TUFF_SCRATCH`, and `TUFF_WHISPER_CACHE`.

## Profiles and interpolation

Two framing profiles are included:

- `live` uses YuNet face detection (`face_frac >= 0.60`, `face_area >= 0.035`) with a cool teal grade.
- `anime` combines YuNet with an edge/saliency fallback when photoreal faces are not detected, applies a higher-saturation grade, and runs `mpdecimate` before frame interpolation.

`--interp` controls how speed-ramped segments are retimed:

- `none`: frame-quantised `setpts` speed ramp only.
- `minterpolate`: `ffmpeg` motion-compensated interpolation (`mci`/`aobmc`/`bidir`).
- `rife`: shells out to `rife-ncnn-vulkan` on `PATH` and raises `BuildError` if the binary is missing.

## Package layout

| Module | Role |
| --- | --- |
| `models.py`, `manifest.py` | Dataclasses, error types, and JSON schema loading |
| `media.py` | `ffmpeg`/`ffprobe` subprocess wrapper, raw frame/audio readers, atomic JSON writes |
| `signals.py`, `metrics.py` | Spectral flux, bass-drop detection, beat-sync error, 8x8 visual signatures |
| `subject.py` | YuNet tracking, saliency fallback, outlier rejection, velocity-clamped pan/crop expressions |
| `hook.py`, `hook_audio.py`, `asr.py` | Speech block splicing, lip-locked spans, audio mixing, ASS subtitle generation, optional Whisper ASR |
| `extract_recipe.py`, `index_source.py` | Reference timing extraction and source candidate scoring |
| `edit.py`, `selection.py`, `render.py` | Cut planning, 8x8 frame deduplication, color grades, ASS filtergraph escaping, concat render |
| `verify.py`, `strips.py`, `audit.py` | Post-render verification checks and contact-sheet inspection |

## Notes on ffmpeg quirks

- Windows/Unix colons, brackets, quotes, and backslashes inside `ass=` filtergraph paths break `ffmpeg` unless escaped specifically for libavfilter syntax; `render.py` escapes paths before assembling the filter string.
- Cut durations are snapped to whole output frames (`round(sec * fps) / fps`) so concatenated segments do not drift ahead of the audio beat grid over long edits.
- Candidate drop clips are compared with 8x8 luminance signatures and kept at least 75 seconds apart in the source timeline to avoid repeating the same scene twice in one drop.

## Limitations

- Rendering is CPU-bound `ffmpeg` re-encoding; `--interp minterpolate` in particular is slow on 1080p+ footage.
- Scene-cut extraction relies on luma delta thresholds, so fast strobe lighting or heavy cross-fades in the reference clip can produce noisy cut grids.
- Without the optional YuNet ONNX file, `live` profile cannot score faces (use `--profile anime` or provide `TUFF_YUNET_MODEL`).
- The pipeline expects the reference clip's audio track to already be trimmed to the section you want to match.

## Development

```bash
ruff check tuff_edit tests
ruff format --check tuff_edit tests
pytest -v
```

## License

[MIT](LICENSE)
