"""CLI entry point for Discord Local FM (`dlfm`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from discord_local_fm.config import (
    MODEL_REFERENCE_FIELDS,
    check_model_reference,
    load_app_config,
    load_dj_personas,
)
from discord_local_fm.core.controller import RadioController


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dlfm",
        description="Discord Local FM — 24/7 local AI Discord FM radio station",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Settings path (default: config.toml, then config.example.toml)",
    )
    parser.add_argument(
        "--djs",
        type=Path,
        help="DJ presets path (default: config/djs.toml, then config/djs.example.toml)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Validate local settings without starting the TUI or connecting to Discord",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check local settings and DJ presets, then exit",
    )
    parser.add_argument(
        "--check-models",
        action="store_true",
        help="Check configured model paths without loading models or connecting",
    )
    return parser


def _local_or_example(local: Path, example: Path) -> Path:
    return local if local.exists() else example


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path = args.config or _local_or_example(Path("config.toml"), Path("config.example.toml"))
    djs_path = args.djs or _local_or_example(
        Path("config/djs.toml"), Path("config/djs.example.toml")
    )

    try:
        cfg = load_app_config(cfg_path)
        djs = load_dj_personas(djs_path)
        if not djs:
            raise ValueError("At least one DJ preset is required")
    except (OSError, ValueError):
        # Do not echo parsed settings or embedded secrets in validation errors.
        print(f"Invalid or missing configuration: {cfg_path} / {djs_path}", file=sys.stderr)
        return 2

    if args.check_models:
        invalid = False
        for section, field in MODEL_REFERENCE_FIELDS:
            reference = getattr(getattr(cfg, section), field)
            if reference is None:
                print(f"{section}.{field}: パス未指定（既存エンジン設定・キャッシュを使用）")
                continue
            try:
                selected = check_model_reference(reference, directory=section == "gpu")
                if section == "llm" and selected.suffix.lower() != ".gguf":
                    raise ValueError("Expected a GGUF entry file")
            except (OSError, ValueError):
                print(f"{section}.{field}: 指定された場所を確認できません", file=sys.stderr)
                invalid = True
            else:
                print(f"{section}.{field}: 参照先あり")
        return 2 if invalid else 0

    if args.check or args.headless or not cfg.ui.default_tui:
        print(
            "設定確認OK（オフライン）: "
            f"{len(djs)} DJ / "
            f"{cfg.batch.tracks_per_batch}曲・{cfg.batch.announcements_per_batch}本"
        )
        return 0

    from discord_local_fm.tui.app import RadioApp

    RadioApp(RadioController(cfg, djs)).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
