# Architecture Tradeoffs & Hard Bugs Fixed

Short record of the design constraints in `tuff-edit` and the bugs that bit first.

---

## 1. `ffmpeg` Filtergraph `ass=` Path Escaping

- **What broke:** Passing subtitle file paths directly into `ass=...` inside an `ffmpeg` `-vf` filterchain fails whenever the path contains `:`, `\`, or `'` (Windows/UNC paths, colons in timestamps/temp dirs, or single-quoted directory names), because `libass` / `avfilter` splits filter arguments on `:` and `,`.
- **Fix (`tuff_edit/render.py::_escape_filter_path`):** Normalize to POSIX slashes, escape `\` -> `\\`, `:` -> `\:`, and `'` -> `\'`, then wrap the result in single quotes inside `grade_filter()`. Concat demuxer entries (`segments.txt`) are likewise written with POSIX paths and verified non-empty via `ffprobe`/size guards before `os.replace()`.

---

## 2. Beat-Grid Alignment Without Sub-Frame Drift

- **What broke:** Reference edit cuts derived from floating-point timestamps (`cuts` + audio `onsets`) accumulate fractional rounding error across 20+ rapid cuts when concatenated at 30 fps, causing late drop cuts to drift off the beat and short sub-frame cuts to encode as 0-frame segments.
- **Fix:**
  - `tuff_edit/signals.py::snap_cuts` nudges reference cuts onto nearby audio onsets within `max_shift=0.045`s while raising `ValueError` if snapping would collapse two adjacent cuts below `1e-3`s.
  - `tuff_edit/edit.py::body_bounds` quantises every boundary to integer frames after `hook_len` (`round(hook_len + round(t * fps) / fps, 6)`) and enforces strictly increasing boundaries (`+ 1.0 / fps` minimum step) so no shot rounds to zero frames.
  - `tuff_edit/render.py::render_video` passes explicit `-frames:v` and `-r fps` per segment, and `tuff_edit/verify.py` checks `sync_80ms >= 70.0%` and `median_beat_err <= 60.0 ms` on the rendered output.

---

## 3. Face-Forward Drop Deduplication

- **What broke:** Ranking source shots solely on motion and YuNet face score picks the same high-energy close-up scene repeatedly across consecutive cuts (or leaks shots from the speech hook into the drop).
- **Fix (`tuff_edit/selection.py`):**
  - `thresholds_for(profile)` enforces strict close-up gates (`live`: `face_frac >= 0.60`, `face_area >= 0.035`; `anime`: `0.10` / `0.004`), while `_relaxed_pool` steps thresholds down only when the strict pool cannot cover every cut.
  - `_option_ok` excludes hook timestamp ranges (`HOOK_EXCLUDE`), enforces `MIN_MOVIE_GAP = 75.0`s separation between chosen source timestamps, and compares 64-cell (8x8) grayscale `frame_signature` vectors via `signature_similarity`, rejecting any candidate above `SIMILARITY_MAX = 0.90`.
  - `tuff_edit/verify.py` re-checks `unique_shots`, `min_gap_45`, `visual_unique_source <= 0.92`, and `visual_unique_frames <= 0.95` on decoded render frames.

---

## 4. Typed Stage Contracts & Strict JSON Boundaries

- **What broke:** Passing untyped `dict` payloads between `extract-recipe`, `index`, `build`, and `verify` hid schema drift (e.g. missing keys, `bool` accepted as `int`/`float`, malformed 64-cell signatures, or missing `rife-ncnn-vulkan` binary) until minutes into an `ffmpeg` encode.
- **Fix (`tuff_edit/models.py`, `tuff_edit/manifest.py`):**
  - Every inter-stage payload (`Recipe`, `Shot`, `Drop`, `Candidate`, `SourceIndex`, `RenderManifest`, `SegmentRecord`) is a `@dataclass(frozen=True)`.
  - Boundary parsers (`recipe_from_dict`, `source_index_from_dict`, `manifest_from_dict`) validate field types explicitly (rejecting `isinstance(value, bool)` on numeric fields and checking exact lengths) and fail fast with typed `TuffError` subclasses (`MediaError`, `RecipeError`, `SourceIndexError`, `BuildError`, `ManifestError`).
