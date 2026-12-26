"""Unified CLI entry point for ANM-v8.2 Pure Universal Runtime (`python -m anm ...`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="anm",
        description="ANM-v8.2 Pure — Local High-Speed Runtime for Oversized (>8 GB) LLMs on 8 GB VRAM",
    )
    sub = ap.add_subparsers(dest="cmd")

    p_srv = sub.add_parser("serve", help="Start the local monochrome streaming UI + OpenAI /v1/* server")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--model", type=str, default=None, help="Initial model ID (see `anm models`)")
    p_srv.add_argument("--ctx", type=str, default="32k", choices=("8k", "16k", "32k"), help="Initial context mode")

    sub.add_parser("models", help="List all auto-discovered local GGUF models and profiles")
    sub.add_parser("scorecard", help="Regenerate publication-grade PNG quality scorecards from verified JSONs")
    sub.add_parser("vram", help="Show live GPU VRAM headroom (Firefox/WDDM safe check)")

    args = ap.parse_args(argv)
    root = _repo_root()

    if args.cmd == "serve":
        from anm.core.server import serve_v8

        serve_v8(port=args.port, initial_model=args.model, ctx_mode=args.ctx)
        return 0

    if args.cmd == "models":
        from anm.core.registry import discover_models

        profs = discover_models(root)
        if not profs:
            print(f"No GGUF models found under {root / 'models'}")
            return 1
        print(f"Discovered {len(profs)} models under {root / 'models'}:\n")
        for mid, p in profs.items():
            sz_gb = p.model_path.stat().st_size / 1e9 if p.model_path.exists() else 0.0
            print(f"  {mid:20s} | {sz_gb:5.2f} GB | {p.arch_kind:13s} | ctx={p.ctx_size // 1024:2d}K | {p.display_name}")
        return 0

    if args.cmd == "scorecard":
        from anm.scorecard import build_all_scorecards

        paths = build_all_scorecards(root)
        for p in paths:
            print(f"Generated: {p}")
        return 0

    if args.cmd == "vram":
        from anm.core.backend import query_vram_status

        used, free = query_vram_status()
        print(f"GPU VRAM: {used} MiB used | {free} MiB free | {used + free} MiB total")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
