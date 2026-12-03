"""Unified `tuff-edit` CLI: extract-recipe, index, build, verify, audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tuff_edit import audit
from tuff_edit.asr import load_transcript
from tuff_edit.build import BuildConfig, build_edit
from tuff_edit.edit import FPS
from tuff_edit.extract_recipe import build_recipe, write_recipe
from tuff_edit.hook import (
    Hook,
    blocks_from_dict,
    blocks_from_transcript,
    plan_hook_blocks,
)
from tuff_edit.index_source import build_index
from tuff_edit.media import load_recipe, read_json, write_json_atomic
from tuff_edit.models import BuildError, TuffError, index_from_dict, index_to_dict
from tuff_edit.verify import verify


def _hook(args: argparse.Namespace) -> Hook:
    if args.hook_blocks_json is not None:
        blocks = blocks_from_dict(read_json(args.hook_blocks_json))
        return plan_hook_blocks(blocks, gap=args.hook_gap)
    if args.hook_start is None or args.hook_end is None:
        raise BuildError("provide --hook-blocks-json, or --hook-start/--hook-end with --transcript")
    if args.transcript is None:
        raise BuildError("--hook-start/--hook-end require --transcript for ASR timings")
    transcript = load_transcript(args.transcript)
    blocks = blocks_from_transcript(transcript, args.hook_start, args.hook_end, args.hook_query)
    return plan_hook_blocks(blocks, gap=args.hook_gap)


def cmd_extract_recipe(args: argparse.Namespace) -> int:
    audio_out = args.audio_out or args.out.parent / "reference_audio.m4a"
    recipe = build_recipe(args.reference, audio_out)
    write_recipe(recipe, args.out)
    print(
        f"recipe: {len(recipe.cuts)} cuts, {len(recipe.onsets)} onsets, "
        f"{len(recipe.drops)} drops, {len(recipe.flash_times)} flashes -> {args.out}"
    )
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    index = build_index(
        args.source,
        args.count,
        args.samples,
        args.workers,
        moments_path=args.moments,
        lead=args.lead,
        tail=args.tail,
        profile=args.profile,
    )
    write_json_atomic(args.out, index_to_dict(index))
    faces = sum(1 for c in index.candidates if c.face_frac >= 0.34)
    print(
        f"index: {len(index.candidates)} shots ({faces} face-forward) "
        f"across {index.body_start:.0f}-{index.body_end:.0f}s -> {args.out}"
    )
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    recipe = load_recipe(args.recipe)
    index = index_from_dict(read_json(args.index))
    config = BuildConfig(
        source=args.source,
        recipe=recipe,
        index=index,
        hook=_hook(args),
        out=args.out,
        fps=args.fps,
        profile=args.profile,
        grade=args.grade,
        interp=args.interp,
        asr_path=args.asr,
        asr_model=args.asr_model,
        asr_cache=args.asr_cache,
    )
    build_edit(config)
    print(f"rendered: {args.out}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    hook = _hook(args) if args.hook_blocks_json is not None else None
    verify(
        args.render,
        args.ref,
        args.recipe,
        args.manifest,
        args.frames,
        args.asr,
        args.fps,
        hook,
        profile=args.profile,
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    return audit.main(list(args.audit_argv))


def _add_hook_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hook-blocks-json", type=Path, default=None)
    parser.add_argument("--hook-start", type=float, default=None)
    parser.add_argument("--hook-end", type=float, default=None)
    parser.add_argument("--hook-query", default=None)
    parser.add_argument("--hook-gap", type=float, default=0.12)
    parser.add_argument("--transcript", type=Path, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tuff-edit", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    extract = sub.add_parser("extract-recipe", help="extract a reference cut grid + audio")
    extract.add_argument("reference", type=Path)
    extract.add_argument("--out", type=Path, default=Path("recipe/recipe.json"))
    extract.add_argument("--audio-out", type=Path, default=None)
    extract.set_defaults(func=cmd_extract_recipe)

    index = sub.add_parser("index", help="build a face-aware source index")
    index.add_argument("source", type=Path)
    index.add_argument("--out", type=Path, default=Path("recipe/source_index.json"))
    index.add_argument("--moments", type=Path, default=None)
    index.add_argument("--count", type=int, default=120)
    index.add_argument("--samples", type=int, default=80)
    index.add_argument("--workers", type=int, default=10)
    index.add_argument("--lead", type=float, default=180.0)
    index.add_argument("--tail", type=float, default=480.0)
    index.add_argument("--profile", choices=["live", "anime"], default="live")
    index.set_defaults(func=cmd_index)

    build = sub.add_parser("build", help="render the edit")
    build.add_argument("source", type=Path)
    build.add_argument("--recipe", type=Path, default=Path("recipe/recipe.json"))
    build.add_argument("--index", type=Path, default=Path("recipe/source_index.json"))
    build.add_argument("--out", type=Path, default=Path("out/tuff_edit.mp4"))
    build.add_argument("--fps", type=int, default=FPS)
    build.add_argument("--profile", choices=["live", "anime"], default="live")
    build.add_argument("--grade", choices=["teal", "neutral", "vivid"], default=None)
    build.add_argument("--interp", choices=["none", "minterpolate", "rife"], default="none")
    build.add_argument("--asr", type=Path, default=None)
    build.add_argument("--asr-model", default="small.en")
    build.add_argument("--asr-cache", default=None)
    _add_hook_args(build)
    build.set_defaults(func=cmd_build)

    verify_cmd = sub.add_parser("verify", help="verify the render against the recipe")
    verify_cmd.add_argument("--render", type=Path, required=True)
    verify_cmd.add_argument("--ref", type=Path, required=True)
    verify_cmd.add_argument("--recipe", type=Path, default=Path("recipe/recipe.json"))
    verify_cmd.add_argument("--manifest", type=Path, default=Path("out/manifest.json"))
    verify_cmd.add_argument("--asr", type=Path, default=None)
    verify_cmd.add_argument("--frames", type=Path, default=Path("out/frames"))
    verify_cmd.add_argument("--fps", type=int, default=30)
    verify_cmd.add_argument("--profile", choices=["live", "anime"], default="live")
    verify_cmd.add_argument("--hook-blocks-json", type=Path, default=None)
    verify_cmd.set_defaults(func=cmd_verify)

    audit_cmd = sub.add_parser("audit", help="strips/ASR/transcript search", add_help=False)
    audit_cmd.add_argument("audit_argv", nargs=argparse.REMAINDER)
    audit_cmd.set_defaults(func=cmd_audit)
    return parser


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else list(argv)
    if raw[:1] == ["audit"]:
        return audit.main(raw[1:])
    args = build_parser().parse_args(raw)
    try:
        return args.func(args)
    except (TuffError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
