# tuff-edit

Typed Python + `ffmpeg` pipeline that re-cuts a source video to a reference edit's timing: cut grid, beat grid, speech hook with burned ASS subtitles, and a face-forward, visually de-duplicated drop.

## Pipeline

```
reference.mp4 ──▶ extract-recipe ──▶ recipe.json (cuts, onsets, bass drops, audio)
                                          │
source.mp4    ──▶ index          ──▶ source_index.json (YuNet/saliency + 8x8 signatures)
                                          │
transcript    ──▶ build ◀─────────────────┘
  / blocks          ├── speech hook (lip-locked spans + ASS subs + channel-safe mix)
                    ├── beat-quantised drop (75s gap + <=0.90 visual dedup + speed ramps)
                    └── segment render + grade + concat ──▶ out/edit.mp4 + manifest.json
                                                                │
out/edit.mp4  ──▶ verify ◀──────────────────────────────────────┘
                    └── ffprobe + beat-sync + YuNet drop-face + frame similarity checks
```

## Quickstart

Requires `ffmpeg` and `ffprobe` on `PATH` (Python `>=3.12`).

```bash
python -m pip install -e . --no-build-isolation --no-deps
tuff-edit --help
```

Optional ASR support (`faster-whisper`):

```bash
python -m pip install -e '.[asr]'
```

The YuNet face detector path defaults to `~/.cache/tuff-edit/face_detection_yunet_2023mar.onnx` and can be overridden with `TUFF_YUNET_MODEL`. `--profile anime` falls back to edge/saliency tracking when YuNet is absent or finds no photoreal faces.

### Step-by-Step CLI

```bash
# 1. Reference edit -> cut grid, onsets, drops, audio
tuff-edit extract-recipe reference.mp4 --out recipe/recipe.json

# 2. Source film -> face-aware candidate index
tuff-edit index source.mp4 --out recipe/source_index.json --profile live

# 3. Build the edit (from ASR timestamps or a saved block preset)
tuff-edit build source.mp4 --recipe recipe/recipe.json \
  --index recipe/source_index.json --out out/edit.mp4 \
  --profile live --grade teal --interp none \
  --transcript source.json --hook-start 2576.4 --hook-end 2586.42

tuff-edit build source.mp4 --recipe recipe/recipe.json \
  --index recipe/source_index.json --out out/edit.mp4 \
  --hook-blocks-json presets/club_rules.json

# 4. Verify the render against the recipe and manifest
tuff-edit verify --render out/edit.mp4 --ref reference.mp4 \
  --recipe recipe/recipe.json --manifest out/manifest.json
```

`run.sh` wraps steps 1–4 end-to-end:

```bash
TUFF_HOOK_JSON=presets/club_rules.json ./run.sh source.mp4 reference.mp4 out/edit.mp4
```

Optional environment variables: `TUFF_HOOK_START`, `TUFF_HOOK_END`, `TUFF_TRANSCRIPT`, `TUFF_HOOK_QUERY`, `TUFF_PROFILE`, `TUFF_GRADE`, `TUFF_INTERP`, `TUFF_WORK`, `TUFF_SCRATCH`, `TUFF_WHISPER_CACHE`.

## Profiles & Interpolation

- **Profiles:** `live` (YuNet face gate `face_frac >= 0.60`, `face_area >= 0.035`, `teal` grade) and `anime` (YuNet + edge/saliency fallback, `vivid` grade, `mpdecimate` before interpolation).
- **Interpolation (`--interp`):** `none` (frame-quantised `setpts` speed ramp), `minterpolate` (`mci`/`aobmc`/`bidir`), or `rife` (`rife-ncnn-vulkan` on `PATH`, failing with `BuildError` if absent).

## Architecture

- `models.py` / `manifest.py` — frozen dataclasses, typed `TuffError` hierarchy, strict JSON boundary validation.
- `media.py` — `ffprobe`/`ffmpeg` subprocess boundary, atomic JSON writes, raw video/audio decoders.
- `signals.py` / `metrics.py` — spectral flux + bass-drop detection, onset snapping, beat-sync error metrics, 64-cell frame signatures.
- `subject.py` — aspect-preserving YuNet tracking, saliency fallback, outlier rejection, velocity-clamped `pan_crop_expr`.
- `hook.py` / `hook_audio.py` — speech block splicing (`0.12s` gaps), lip-locked spans, channel-safe mixing, ASS generation.
- `extract_recipe.py` / `index_source.py` — reference timing extraction and candidate scoring.
- `edit.py` / `selection.py` / `render.py` — frame-quantised timing, visual deduplication, grades, ASS path escaping, concat render.
- `verify.py` / `strips.py` / `audit.py` / `asr.py` — post-render verification gates, contact strips, transcript search, optional Whisper ASR.

See [docs/hard-bugs.md](docs/hard-bugs.md) for engineering notes on filtergraph escaping, beat-grid quantisation, drop deduplication, and typed contracts.

## Checks

```bash
python -m pytest -q
ruff check .
ruff format --check .
```
