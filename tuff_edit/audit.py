"""Technical audit: strips, ASR, transcript search. All paths are CLI/env driven."""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

from tuff_edit.asr import (
    AsrError,
    Transcript,
    load_model,
    load_transcript,
    transcribe_file,
    write_transcript,
)
from tuff_edit.models import TuffError
from tuff_edit.strips import make_strip

_WS = re.compile(r"\s+")


def default_scratch() -> Path:
    return Path(os.environ.get("TUFF_SCRATCH", Path.cwd() / "scratch")).expanduser()


def default_cache() -> str | None:
    return os.environ.get("TUFF_WHISPER_CACHE") or None


def _progress(done: float, total: float) -> None:
    print(
        f"  asr {done:7.1f}/{total:7.1f}s ({done / max(total, 1) * 100:5.1f}%)",
        file=sys.stderr,
        flush=True,
    )


def cmd_strips(args: argparse.Namespace) -> int:
    for name in args.names:
        src = args.dir / f"{name}.mp4"
        dest = args.out / f"{name}_strip.png"
        started = time.monotonic()
        make_strip(src, dest, count=args.count, tile=args.tile)
        print(f"{dest} {dest.stat().st_size}B {time.monotonic() - started:.1f}s")
    return 0


def _one_transcript(
    src: Path, model_name: str, cache: str | None, threads: int, language: str | None
) -> Transcript:
    model = load_model(model_name, cpu_threads=threads, download_root=cache)
    return transcribe_file(src, model, model_name, language=language, on_progress=_progress)


def cmd_asr(args: argparse.Namespace) -> int:
    files = sorted(args.dir.glob(args.glob))
    if not files:
        raise AsrError(f"no files matching {args.glob} in {args.dir}")
    model = load_model(args.model, cpu_threads=args.threads, download_root=args.cache)
    music_only = []
    for src in files:
        started = time.monotonic()
        transcript = transcribe_file(
            src, model, args.model, language=args.language, on_progress=_progress
        )
        elapsed = time.monotonic() - started
        write_transcript(args.out / f"{src.stem}.asr.json", transcript)
        verdict = "SPEECH" if transcript.has_speech(8) else "MUSIC/NO-SPEECH"
        if not transcript.has_speech(8):
            music_only.append(src.stem)
        print(f"\n== {src.name} ({verdict}, {elapsed:.1f}s) ==")
        for seg in transcript.segments:
            print(f"[{seg.start:7.2f}-{seg.end:7.2f}] {seg.text}")
    print(f"\nno-speech: {music_only or 'none'}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    transcript = load_transcript(args.json)
    hits = search_segments(transcript, args.terms.split(","), context=args.context)
    for term, matches in hits.items():
        print(f"\n### {term} ({len(matches)} hits)")
        for match in matches:
            print(f"[{match.start:7.2f}] {match.text}")
    return 0


def cmd_film(args: argparse.Namespace) -> int:
    src = Path(args.src)
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} exists, skipping (use --force)", file=sys.stderr)
        return 0
    started = time.monotonic()
    transcript = _one_transcript(src, args.model, args.cache, args.threads, "en")
    write_transcript(out, transcript)
    print(
        f"\nwrote {out} ({len(transcript.segments)} segments, "
        f"{time.monotonic() - started:.1f}s, {transcript.duration:.1f}s audio)"
    )
    return 0


def search_segments(
    transcript: Transcript, terms: list[str], *, context: int = 1
) -> dict[str, list]:
    """Case/whitespace-insensitive phrase search; keeps neighbours for context."""
    segments = transcript.segments
    result: dict[str, list] = {}
    for term in terms:
        needle = _WS.sub(" ", term.lower()).strip()
        if not any(ch.isalnum() for ch in needle):
            continue
        kept: dict[int, object] = {}
        for index, seg in enumerate(segments):
            if needle not in _WS.sub(" ", seg.text.lower()).strip():
                continue
            lo = max(0, index - context)
            hi = min(len(segments), index + context + 1)
            for near in range(lo, hi):
                kept.setdefault(near, segments[near])
        result[term.strip()] = [kept[key] for key in sorted(kept)]
    return result


def build_parser() -> argparse.ArgumentParser:
    scratch = default_scratch()
    parser = argparse.ArgumentParser(prog="tuff-edit audit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    strips = sub.add_parser("strips", help="render 4x1 contact strips")
    strips.add_argument("--dir", type=Path, default=scratch / "tt_edits")
    strips.add_argument("--out", type=Path, default=scratch / "ref_frames")
    strips.add_argument("--names", nargs="+", required=True)
    strips.add_argument("--count", type=int, default=4)
    strips.add_argument("--tile", type=int, default=360)
    strips.set_defaults(func=cmd_strips)

    asr = sub.add_parser("asr", help="transcribe every match in a directory")
    asr.add_argument("--dir", type=Path, default=scratch / "tt_edits")
    asr.add_argument("--glob", default="*.mp4")
    asr.add_argument("--out", type=Path, default=scratch / "asr")
    asr.add_argument("--model", default="small.en")
    asr.add_argument("--cache", default=default_cache())
    asr.add_argument("--threads", type=int, default=10)
    asr.add_argument("--language", default="en")
    asr.set_defaults(func=cmd_asr)

    search = sub.add_parser("search", help="grep a transcript JSON")
    search.add_argument("--json", type=Path, required=True)
    search.add_argument("--terms", required=True, help="comma-separated phrases")
    search.add_argument("--context", type=int, default=1)
    search.set_defaults(func=cmd_search)

    film = sub.add_parser("film", help="transcribe a feature to JSON+SRT")
    film.add_argument("--src", required=True)
    film.add_argument("--out", type=Path, required=True)
    film.add_argument("--model", default="small.en")
    film.add_argument("--cache", default=default_cache())
    film.add_argument("--threads", type=int, default=10)
    film.add_argument("--force", action="store_true")
    film.set_defaults(func=cmd_film)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (TuffError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
