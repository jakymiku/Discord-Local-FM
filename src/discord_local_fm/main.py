"""CLI entry point for Discord Local FM (`dlfm`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager, nullcontext
from logging.handlers import RotatingFileHandler
from pathlib import Path

from discord_local_fm.config import (
    MODEL_REFERENCE_FIELDS,
    AppConfig,
    check_model_reference,
    load_app_config,
    load_dj_personas,
)
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.models import DJPersona


class CliError(ValueError):
    """A CLI message safe for display."""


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
        help="Run without the TUI; without services, validate settings and exit",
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
    parser.add_argument("--check-engines", action="store_true", help="Inspect engine paths only")
    parser.add_argument("--smoke", action="store_true", help="Generate one local test program")
    parser.add_argument(
        "--compare-music", action="store_true", help="Render a short ACE/YuE2 comparison locally"
    )
    parser.add_argument("--launcher", action="store_true", help="Open the Discord FM launcher")
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Play radio directly to local PC speakers without Discord",
    )
    parser.add_argument("--discord", action="store_true", help="Enable the configured Discord bot")
    parser.add_argument(
        "--mcp", action="store_true", help="Enable the configured local MCP service"
    )
    parser.add_argument("--data-dir", type=Path, help="Output directory (default: data)")
    parser.add_argument(
        "--setup", action="store_true", help="自動セットアップ (--headless で診断JSON)"
    )
    parser.add_argument("--update", action="store_true", help="更新確認")
    parser.add_argument("--apply", action="store_true", help="更新を適用")
    parser.add_argument("--library", action="store_true", help="過去曲一覧を表示")
    parser.add_argument("--play-track", help="最初に再生する過去曲の番号またはファイル名")
    return parser


def _local_or_example(local: Path, example: Path) -> Path:
    return local if local.exists() else example


async def _run_until_one_stops(tasks: list[Coroutine]) -> None:
    """Keep services in one process; exiting any owner cancels and reaps peers."""
    pending = [asyncio.create_task(coro) for coro in tasks]
    try:
        done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in pending:
            if not task.done():
                task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


def _private_setting(key: str, cfg_path: Path) -> str:
    from dotenv import dotenv_values

    value = os.environ.get(key)
    if value is None:
        env_file = cfg_path.absolute().parent / ".env"
        if env_file.is_file():
            value = dotenv_values(env_file, interpolate=False).get(key)
    return (value or "").strip()


@contextmanager
def _runtime_log(data_dir: Path, *secrets: str) -> Iterator[None]:
    path = data_dir.absolute() / "logs" / "radio.log"
    targets = [path, path.with_suffix(".log.1"), path.with_suffix(".log.2"), *path.parents]
    handler = None
    try:
        if not any(p.is_symlink() or p.is_junction() for p in targets):
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                path, maxBytes=1024 * 1024, backupCount=2, encoding="utf-8"
            )
    except OSError:
        pass  # Logging is optional on read-only or inaccessible storage.
    if handler is None:
        yield
        return

    class RuntimeFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            # Exception bodies can contain credentials or user input.
            prefix = f"{self.formatTime(record)} {record.levelname} {record.name}"
            line = f"{prefix} {record.getMessage()}"
            if record.exc_info:
                line += f" ({type(record.exc_info[1]).__name__})"
            for secret in secrets:
                if secret:
                    line = line.replace(secret, "[redacted]")
            return line

    logger = logging.getLogger("discord_local_fm")
    previous = logger.level
    handler.setFormatter(RuntimeFormatter())
    handler.setLevel(logging.INFO)
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)
        handler.close()


async def _run_station(
    cfg: AppConfig,
    djs: dict[str, DJPersona],
    *,
    cfg_path: Path,
    data_dir: Path,
    enable_discord: bool,
    enable_mcp: bool,
    with_tui: bool,
    enable_standalone: bool = False,
    play_track: str | None = None,
) -> None:
    from discord_local_fm.core.station import create_station

    if enable_mcp and not cfg.mcp.enabled:
        raise CliError("MCP is disabled in config")
    stdio = enable_mcp and cfg.mcp.transport == "stdio"
    playback = enable_discord or enable_standalone
    if stdio and playback:
        raise CliError("MCP stdio is exclusive; select loopback HTTP to share with playback")
    discord_token = _private_setting("DISCORD_TOKEN", cfg_path) if enable_discord else ""
    if enable_discord and (
        cfg.discord.guild_id <= 0
        or not discord_token
        or discord_token == "your_discord_bot_token_here"
    ):
        raise CliError("Discord needs an explicit guild ID and bot token")
    if enable_mcp and not stdio:
        cfg.mcp.auth_token = _private_setting("DLFM_MCP_AUTH_TOKEN", cfg_path) or cfg.mcp.auth_token
        if not cfg.mcp.auth_token:
            raise CliError("Loopback MCP HTTP requires a bearer token")

    ffmpeg = "ffmpeg"
    if playback or enable_mcp:
        from discord_local_fm.engines import resolve_engines

        engines = resolve_engines(cfg)
        report = engines.report()
        external_cpu = os.environ.get("DLFM_LLM_EXTERNAL_CPU") == "1"
        installed = tuple(
            name
            for name, state in report.items()
            if state == "ok" and not (name == "llm" and external_cpu)
        )
        try:
            if playback:
                ffmpeg = engines.require("ffmpeg")
            engines.activate(cfg, required=installed)
        except ValueError as exc:
            raise CliError("エンジンの参照先を --check-engines で確認してください") from exc

    station = create_station(cfg, djs, data_dir=data_dir)
    if play_track is not None:
        try:
            target = int(play_track) if play_track.isdecimal() else play_track
            station.controller.queue_library_track(target, data_dir=data_dir)
        except ValueError:
            raise CliError("指定された過去曲を予約できません。") from None
    tasks: list[Coroutine] = []
    spectrum = None
    if playback and with_tui:
        from discord_local_fm.core.spectrum import Spectrum

        spectrum = Spectrum()
    if enable_discord:
        from discord_local_fm.bot.discord_radio import create_bot

        async def discord_service() -> None:
            bot = create_bot(
                station.controller,
                station.scheduler,
                prebake=station.prebake,
                ffmpeg=ffmpeg,
                spectrum=spectrum,
            )
            async with bot:
                await bot.start(discord_token)

        tasks.append(discord_service())
    if enable_standalone:
        from discord_local_fm.core.local_player import LocalRadioPlayer

        player = LocalRadioPlayer(
            station.controller, station.scheduler, ffmpeg=ffmpeg, spectrum=spectrum
        )
        tasks.append(player.run())
    if enable_mcp:
        from discord_local_fm.mcp.server import run_mcp

        tasks.append(run_mcp(station.controller, prebake=station.prebake))
    if with_tui and not stdio:
        from discord_local_fm.tui.app import RadioApp

        tasks.append(
            RadioApp(
                station.controller,
                live=True,
                standalone=enable_standalone,
                data_dir=data_dir,
                config_path=cfg_path,
                prebake=station.prebake,
                list_shows=station.list_shows,
                spectrum=spectrum.render_colored if spectrum is not None else None,
            ).run_async()
        )
    runtime_log = _runtime_log(data_dir, discord_token, cfg.mcp.auth_token)
    with runtime_log if playback else nullcontext():
        await _run_until_one_stops(tasks)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    check_count = sum(
        (
            args.check,
            args.check_models,
            args.check_engines,
            args.smoke,
            args.compare_music,
            args.setup,
            args.update,
        )
    )
    if args.play_track is not None and not (args.discord or args.standalone):
        parser.error("--play-track requires --discord or --standalone")
    if args.library:
        tracks = RadioController(AppConfig(), {}).list_library_tracks(
            data_dir=args.data_dir or Path("data")
        )
        for i, meta in enumerate(tracks, 1):
            print(
                f"{i}. {meta.title}（お題：{meta.theme or 'なし'}） / 曲調：{meta.mood}"
                f" / {meta.duration_sec}秒 / {meta.filename}"
            )
        if not tracks:
            print("過去曲がありません。")
        return 0
    if args.headless and (args.discord or args.standalone):
        logging.basicConfig()
        logging.getLogger("discord_local_fm").setLevel(logging.INFO)
    if args.discord and args.standalone:
        parser.error("--standalone and --discord are mutually exclusive")
    if args.launcher and (check_count or args.headless):
        parser.error("Launcher requires interactive mode without checks")
    if check_count > 1 or (check_count and (args.discord or args.standalone or args.mcp)):
        parser.error("Choose one check or smoke mode, without Discord/standalone/MCP")
    if args.apply and not args.update:
        parser.error("--apply requires --update")
    if args.setup and args.headless:
        from discord_local_fm.setup_manager import (
            probe_hardware,
            recommend_llm_options,
            recommend_profile,
        )

        spec = probe_hardware()
        print(
            json.dumps(
                {
                    "hardware": spec.model_dump(),
                    "profile": recommend_profile(spec).model_dump(),
                    "llm_options": [v.model_dump() for v in recommend_llm_options(spec)],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    data_dir = args.data_dir or Path("data")
    cfg_path = args.config or _local_or_example(Path("config.toml"), Path("config.example.toml"))
    djs_path = args.djs or _local_or_example(
        Path("config/djs.toml"), Path("config/djs.example.toml")
    )

    try:
        if args.setup or args.update:
            cfg = load_app_config(cfg_path) if cfg_path.exists() else AppConfig()
            ctrl = RadioController(cfg, {})
            path = args.config or Path("config.toml")
            if args.update:
                return (
                    0
                    if asyncio.run(ctrl.run_setup(path, action="update" if args.apply else "check"))
                    else 2
                )
            from discord_local_fm.tui.setup_ui import SetupWizardApp

            SetupWizardApp(ctrl, path).run()
            return 0
        cfg = load_app_config(cfg_path)
        djs = load_dj_personas(djs_path)
        if not djs:
            raise ValueError("At least one DJ preset is required")
    except (OSError, ValueError):
        # Do not echo parsed settings or embedded secrets in validation errors.
        print(f"Invalid or missing configuration: {cfg_path} / {djs_path}", file=sys.stderr)
        return 2

    if args.config is None:
        cfg_path = Path("config.toml")
    if args.launcher:
        from discord_local_fm.tui.app import LauncherApp

        choice = LauncherApp(RadioController(cfg, djs), config_path=cfg_path).run()
        if choice is None:
            return 0
        args.discord = choice == "discord"
        args.standalone = choice == "standalone"

    if args.check_models:
        invalid = False
        for section, field in MODEL_REFERENCE_FIELDS:
            reference = getattr(getattr(cfg, section), field)
            if reference is None:
                print(f"{section}.{field}: パス未指定（既存エンジン設定・キャッシュを使用）")
                continue
            try:
                if section == "llm":
                    from discord_local_fm.core.llm_session import check_llm_model

                    check_llm_model(reference)
                else:
                    check_model_reference(reference, directory=field == "acemusic_models_dir")
            except (OSError, ValueError):
                print(f"{section}.{field}: 指定された場所を確認できません", file=sys.stderr)
                invalid = True
            else:
                print(f"{section}.{field}: 参照先あり")
        return 2 if invalid else 0

    if any(
        (
            args.check_engines,
            args.smoke,
            args.compare_music,
            args.discord,
            args.standalone,
            args.mcp,
        )
    ):
        try:
            if args.check_engines:
                from discord_local_fm.engines import resolve_engines

                print(json.dumps(resolve_engines(cfg).report(), ensure_ascii=False, indent=2))
            elif args.compare_music:
                from discord_local_fm.music_compare import run_music_compare

                try:
                    report = asyncio.run(run_music_compare(cfg, data_dir))
                except (OSError, ValueError, RuntimeError) as exc:
                    raise CliError(
                        "ACE/YuE2 比較に失敗。AUDIO_ENGINE_FOLLOWUP.md の設定を確認。"
                    ) from exc
                print(json.dumps(report, ensure_ascii=False, indent=2))
                return 0 if report.get("selected") == "yue2" else 2
            elif args.smoke:
                from discord_local_fm.smoke import run_smoke

                report = asyncio.run(run_smoke(cfg, djs, data_dir=data_dir))
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                asyncio.run(
                    _run_station(
                        cfg,
                        djs,
                        cfg_path=cfg_path,
                        data_dir=data_dir,
                        enable_discord=args.discord,
                        enable_standalone=args.standalone,
                        play_track=args.play_track,
                        enable_mcp=args.mcp,
                        with_tui=args.launcher or (cfg.ui.default_tui and not args.headless),
                    )
                )
        except KeyboardInterrupt:
            return 130
        except Exception as exc:
            # Unknown exceptions may contain secrets or model paths.
            from discord_local_fm.smoke import SmokeError

            msg = str(exc) if isinstance(exc, (SmokeError, CliError)) else type(exc).__name__
            print(f"起動またはテストに失敗: {msg}", file=sys.stderr)
            return 2
        return 0

    if args.check or args.headless or not cfg.ui.default_tui:
        print(
            "設定確認OK（オフライン）: "
            f"{len(djs)} DJ / "
            f"{cfg.batch.tracks_per_batch}曲・{cfg.batch.announcements_per_batch}本"
        )
        return 0

    from discord_local_fm.tui.app import RadioApp

    ctrl = RadioController(cfg, djs)
    ctrl.data_dir = data_dir
    RadioApp(ctrl).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
