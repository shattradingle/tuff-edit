#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

SOURCE="${1:-${TUFF_SOURCE:-}}"
REFERENCE="${2:-${TUFF_REF:-}}"
OUT="${3:-${TUFF_OUT:-out/tuff_edit.mp4}}"
WORK="${TUFF_WORK:-recipe}"
PROFILE="${TUFF_PROFILE:-live}"
INTERP="${TUFF_INTERP:-none}"
GRADE_ARGS=()
if [[ -n "${TUFF_GRADE:-}" ]]; then
  GRADE_ARGS=(--grade "$TUFF_GRADE")
fi
CMD="${TUFF_CMD:-tuff-edit}"

if [[ -z "$SOURCE" || -z "$REFERENCE" ]]; then
  echo "usage: $0 <source.mp4> <reference.mp4> [out.mp4]" >&2
  echo "   or: TUFF_SOURCE=... TUFF_REF=... TUFF_OUT=... $0" >&2
  exit 2
fi
if ! command -v "$CMD" >/dev/null 2>&1; then
  echo "tuff-edit not on PATH; activate the venv or set TUFF_CMD" >&2
  exit 127
fi

mkdir -p "$WORK" "$(dirname "$OUT")"
"$CMD" extract-recipe "$REFERENCE" --out "$WORK/recipe.json" \
  --audio-out "$WORK/reference_audio.m4a"
"$CMD" index "$SOURCE" --out "$WORK/source_index.json" --profile "$PROFILE"

HOOK_ARGS=()
if [[ -n "${TUFF_HOOK_JSON:-}" ]]; then
  HOOK_ARGS=(--hook-blocks-json "$TUFF_HOOK_JSON")
elif [[ -n "${TUFF_HOOK_START:-}" && -n "${TUFF_HOOK_END:-}" && -n "${TUFF_TRANSCRIPT:-}" ]]; then
  HOOK_ARGS=(--hook-start "$TUFF_HOOK_START" --hook-end "$TUFF_HOOK_END" \
    --transcript "$TUFF_TRANSCRIPT")
  if [[ -n "${TUFF_HOOK_QUERY:-}" ]]; then
    HOOK_ARGS+=(--hook-query "$TUFF_HOOK_QUERY")
  fi
else
  echo "set TUFF_HOOK_JSON or TUFF_HOOK_START/TUFF_HOOK_END/TUFF_TRANSCRIPT" >&2
  exit 2
fi

"$CMD" build "$SOURCE" --recipe "$WORK/recipe.json" --index "$WORK/source_index.json" \
  --out "$OUT" --profile "$PROFILE" --interp "$INTERP" "${GRADE_ARGS[@]}" "${HOOK_ARGS[@]}"
"$CMD" verify --render "$OUT" --ref "$REFERENCE" --recipe "$WORK/recipe.json" \
  --manifest "$(dirname "$OUT")/manifest.json" "${HOOK_ARGS[@]}"
