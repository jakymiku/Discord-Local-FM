"""Service entry point wiring without a network or terminal session."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from discord_local_fm.config import AppConfig, load_dj_personas
from discord_local_fm.main import _run_station


@pytest.mark.parametrize("with_tui", [True, False])
async def test_discord_wires_one_spectrum_only_with_tui(tmp_path, monkeypatch, with_tui):
    cfg = AppConfig()
    cfg.discord.guild_id = 123
    from pathlib import Path

    djs = load_dj_personas(Path("config/djs.example.toml"))
    monkeypatch.setenv("DISCORD_TOKEN", "fixture")
    engines = Mock()
    engines.require.return_value = "/path/to/ffmpeg"
    engines.report.return_value = {}
    monkeypatch.setattr("discord_local_fm.engines.resolve_engines", lambda _: engines)

    class Bot:
        start = AsyncMock()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    fake_bot = Mock(return_value=Bot())
    fake_app = Mock(return_value=SimpleNamespace(run_async=AsyncMock()))
    monkeypatch.setattr("discord_local_fm.bot.discord_radio.create_bot", fake_bot)
    monkeypatch.setattr("discord_local_fm.tui.app.RadioApp", fake_app)

    async def gather(jobs):
        await asyncio.gather(*jobs)

    monkeypatch.setattr("discord_local_fm.main._run_until_one_stops", gather)
    await _run_station(
        cfg, djs, cfg_path=tmp_path / "config.toml", data_dir=tmp_path,
        enable_discord=True, enable_mcp=False, with_tui=with_tui,
    )
    spectrum = fake_bot.call_args.kwargs["spectrum"]
    if with_tui:
        assert fake_app.call_args.kwargs["config_path"] == tmp_path / "config.toml"
        assert spectrum is not None
        assert fake_app.call_args.kwargs["spectrum"].__self__ is spectrum
        assert fake_app.call_args.kwargs["list_shows"]() == []
    else:
        assert spectrum is None
        fake_app.assert_not_called()
