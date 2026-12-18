"""Offline config validation through the normal CLI entry point."""

from pathlib import Path

import pytest

from discord_local_fm.main import main

ROOT = Path(__file__).resolve().parents[1]


def test_headless_checks_settings_without_starting_services(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    assert main(["--headless"]) == 0
    assert "設定確認OK" in capsys.readouterr().out


def test_bad_config_does_not_echo_secret(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    wrong = tmp_path / "broken.toml"
    wrong.write_text("test-token = secret-canary", encoding="utf-8")
    assert main(["--check", "--config", str(wrong)]) == 2
    assert "secret-canary" not in capsys.readouterr().err


def test_controller_switches_shared_gpu_gate(monkeypatch):
    from discord_local_fm.config import AppConfig
    from discord_local_fm.core.controller import RadioController

    monkeypatch.chdir(ROOT)
    ctrl = RadioController(AppConfig(), {})
    assert ctrl.gpu.state is ctrl.state
    ctrl.set_gamemode(True)
    assert ctrl.gpu.gamemode_enabled
    ctrl.set_gamemode(False)
    assert not ctrl.gpu.gamemode_enabled


def test_explicit_missing_settings_do_not_silently_use_samples(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    path = tmp_path / "missing.toml"
    assert main(["--check", "--config", str(path)]) == 2
    assert str(path) in capsys.readouterr().err


def test_default_cli_launches_local_tui(monkeypatch):
    from discord_local_fm.tui import app

    monkeypatch.chdir(ROOT)
    seen = []

    class FakeApp:
        def __init__(self, controller):
            seen.append(controller)

        def run(self):
            seen.append("ran")

    monkeypatch.setattr(app, "RadioApp", FakeApp)
    assert main([]) == 0
    assert seen[1] == "ran"
    assert set(seen[0].djs) == {"dj_1", "dj_2", "dj_3"}


def test_batch_config_uses_preset_defaults_without_discarding_explicit_counts(tmp_path):
    from discord_local_fm.config import load_app_config
    from discord_local_fm.core.models import BatchProfile

    path = tmp_path / "batch.toml"
    path.write_text('[batch]\nprofile="low_load"\n', encoding="utf-8")
    cfg = load_app_config(path)
    assert cfg.batch.profile == BatchProfile.LOW_LOAD
    assert cfg.batch.tracks_per_batch == 4
    path.write_text('[batch]\nprofile="low_load"\ntracks_per_batch=3\n', encoding="utf-8")
    cfg = load_app_config(path)
    assert cfg.batch.profile == BatchProfile.CUSTOM
    assert cfg.batch.tracks_per_batch == 3


def test_model_check_keeps_absolute_paths_and_resolves_relative_to_config(
    tmp_path, monkeypatch, capsys
):
    from discord_local_fm.config import load_app_config
    from discord_local_fm.core.llm_client import LLMClient

    bundle = tmp_path / "station"
    bundled = bundle / "models" / "llm" / "日本語.gguf"
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"GGUF demo")
    external = tmp_path / "elsewhere full.safetensors"
    external.write_bytes(b"not a real model")
    cfg = bundle / "config.toml"
    cfg.write_text(
        "[llm]\nmodel_path = 'models/llm/日本語.gguf'\n"
        f"[tts]\nfull_checkpoint_path = '{external.as_posix()}'\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(ROOT)
    assert main(["--check-models", "--config", str(cfg)]) == 0
    assert capsys.readouterr().out.count("参照先あり") == 2
    config = load_app_config(cfg)
    assert config.tts.full_checkpoint_path == external
    assert LLMClient(config.llm).server_args[-2:] == ("--model", str(bundled))
    bundled.unlink()
    assert main(["--check-models", "--config", str(cfg)]) == 2
    assert "llm.model_path" in capsys.readouterr().err


def test_smoke_mode_cannot_enable_discord_or_mcp():
    with pytest.raises(SystemExit) as caught:
        main(["--smoke", "--discord", "--mcp"])
    assert caught.value.code == 2


async def test_services_shut_down_together_when_one_finishes():
    import asyncio

    from discord_local_fm.main import _run_until_one_stops

    ready = asyncio.Event()
    closed = asyncio.Event()

    async def service():
        try:
            ready.set()
            await asyncio.Future()
        finally:
            closed.set()

    await _run_until_one_stops([service(), ready.wait()])
    assert closed.is_set()


def test_shared_controller_mood_news_and_skip_callbacks():
    from discord_local_fm.config import AppConfig
    from discord_local_fm.core.controller import RadioController

    config = AppConfig()
    ctrl = RadioController(config, {})
    calls = []
    ctrl.set_news_handler(calls.append)
    ctrl.set_skip_handler(lambda: calls.append("skip") or True)
    assert not ctrl.trigger_news("weather")
    config.intel.enabled = True
    assert ctrl.trigger_news("rail")
    assert ctrl.set_mood("  雨のジャズ  ", now=True) == "雨のジャズ"
    assert calls == ["rail", "skip"]


@pytest.mark.parametrize("choice", ["discord", "standalone"])
def test_launcher_uses_local_save_target_and_starts_live(tmp_path, monkeypatch, choice):
    from unittest.mock import AsyncMock

    from discord_local_fm.tui.app import LauncherApp

    monkeypatch.chdir(tmp_path)
    example = tmp_path / "config.example.toml"
    example.write_text("[ui]\ndefault_tui = false\n", encoding="utf8")

    def launch(app):
        assert app.config_path == Path("config.toml")
        app.controller.select_guild(42, "FM")
        return choice

    station = AsyncMock()
    monkeypatch.setattr(LauncherApp, "run", launch)
    monkeypatch.setattr("discord_local_fm.main._run_station", station)
    assert main(["--launcher", "--djs", str(ROOT / "config/djs.example.toml")]) == 0
    station.assert_awaited_once()
    assert station.await_args.args[0].discord.guild_id == 42
    assert station.await_args.kwargs["enable_discord"] == (choice == "discord")
    assert station.await_args.kwargs["enable_standalone"] == (choice == "standalone")
    assert station.await_args.kwargs["with_tui"]
    assert station.await_args.kwargs["cfg_path"] == Path("config.toml")


def test_setup_cli(tmp_path, monkeypatch, capsys):
    import json

    from discord_local_fm.setup_manager import SetupManager, UpdateInfo

    monkeypatch.chdir(tmp_path)
    assert main(["--setup", "--headless"]) == 0
    assert json.loads(capsys.readouterr().out)["profile"]["llm"]

    async def check(self):
        return [UpdateInfo(component_id="ffmpeg", status="update_available")]

    monkeypatch.setattr(SetupManager, "check_updates", check)
    assert main(["--update"]) == 0
    assert "update_available" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_standalone_exclusive():
    for option in ("--discord", "--check", "--smoke", "--setup", "--update"):
        with pytest.raises(SystemExit) as exc:
            main(["--standalone", option])
        assert exc.value.code == 2


def test_standalone_without_discord(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from discord_local_fm.core.local_player import LocalRadioPlayer

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DISCORD_TOKEN", raising=False)
    Path("config.toml").write_text("[discord]\nguild_id = 0\n", encoding="utf8")
    engines = Mock()
    engines.report.return_value = {"ffmpeg": "ok"}
    engines.require.return_value = "local-ffmpeg"
    monkeypatch.setattr("discord_local_fm.engines.resolve_engines", lambda cfg: engines)
    run = AsyncMock()
    monkeypatch.setattr(LocalRadioPlayer, "run", run)
    args = ["--standalone", "--headless", "--djs", str(ROOT / "config/djs.example.toml")]
    assert main(args) == 0
    run.assert_awaited_once()
    engines.require.assert_called_once_with("ffmpeg")
    engines.activate.assert_called_once()
    folder = tmp_path / "data" / "tracks"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("a.mp3", "z.mp3"):
        (folder / name).write_bytes(b"fixture")

    async def first(player):
        assert (await player.scheduler.next_segment()).audio_path.name == "z.mp3"

    monkeypatch.setattr(LocalRadioPlayer, "run", first)
    assert main([*args, "--play-track", "z.mp3"]) == 0
    assert main([*args, "--play-track", "0"]) == 2
    monkeypatch.setattr(LocalRadioPlayer, "run", run)
    Path("config.toml").write_text('[mcp]\nenabled = true\ntransport = "stdio"\n')
    assert main([*args, "--mcp"]) == 2
    run.assert_awaited_once()


def test_library_cli(tmp_path, capsys):
    from discord_local_fm.core.catalog import record_track_metadata
    from discord_local_fm.core.models import TrackMetadata

    (tmp_path / "tracks").mkdir(exist_ok=True)
    (tmp_path / "tracks" / "one.mp3").write_bytes(b"test")
    record_track_metadata(
        tmp_path, TrackMetadata(filename="one.mp3", title="街", theme="夜風", mood="jazz")
    )

    assert main(["--library", "--data-dir", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert all(s in output for s in ("1.", "街", "夜風", "jazz", "165秒", "one.mp3"))
