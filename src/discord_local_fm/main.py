"""CLI entry point for Discord Local FM (`dlfm`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from discord_local_fm.config import load_app_config, load_dj_personas


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dlfm",
        description="Discord Local FM — 24/7 local AI Discord FM radio station",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.toml"),
        help="Path to config.toml (falls back to config.example.toml if missing)",
    )
    parser.add_argument(
        "--djs",
        type=Path,
        default=Path("config/djs.toml"),
        help="Path to djs.toml (falls back to config/djs.example.toml if missing)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Textual TUI",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path = args.config if args.config.exists() else Path("config.example.toml")
    djs_path = args.djs if args.djs.exists() else Path("config/djs.example.toml")

    cfg = load_app_config(cfg_path)
    djs = load_dj_personas(djs_path)

    mode = "headless" if args.headless or not cfg.ui.default_tui else "tui"
    print(
        f"Discord Local FM initialized ({mode} mode) — "
        f"model={cfg.llm.model}, batch={cfg.batch.tracks_per_batch}T/{cfg.batch.announcements_per_batch}A, "
        f"DJs={list(djs.keys())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
