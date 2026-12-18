"""Service entry point wiring without a network or terminal session."""

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from discord_local_fm.config import AppConfig, load_dj_personas
from discord_local_fm.main import _run_station, _runtime_log


@pytest.mark.parametrize("with_tui", [True, False])
async def test_discord_wires_one_spectrum_only_with_tui(tmp_path, monkeypatch, with_tui):
    cfg = AppConfig()
    cfg.discord.guild_id = 123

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
        logger = logging.getLogger("discord_local_fm.core.scheduler")
        logger.info("再生開始 %s", "fixture")
        logger.debug("debug-only")
        try:
            raise ValueError("private-detail")
        except ValueError:
            logger.exception("generation failed")
        await asyncio.gather(*jobs)

    monkeypatch.setattr("discord_local_fm.main._run_until_one_stops", gather)
    await _run_station(
        cfg, djs, cfg_path=tmp_path / "config.toml", data_dir=tmp_path,
        enable_discord=True, enable_mcp=False, with_tui=with_tui,
    )
    content = (tmp_path / "logs/radio.log").read_text(encoding="utf-8")
    assert "再生開始 [redacted]" in content and "ValueError" in content
    assert all(value not in content for value in ("fixture", "private-detail", "debug-only"))
    spectrum = fake_bot.call_args.kwargs["spectrum"]
    if with_tui:
        assert fake_app.call_args.kwargs["config_path"] == tmp_path / "config.toml"
        assert spectrum is not None
        assert fake_app.call_args.kwargs["spectrum"].__self__ is spectrum
        assert fake_app.call_args.kwargs["list_shows"]() == []
    else:
        assert spectrum is None
        fake_app.assert_not_called()


@pytest.mark.parametrize("link", ["is_symlink", "is_junction"])
@pytest.mark.parametrize("name", ["logs", "logs/radio.log", "logs/radio.log.1"])
def test_runtime_log_skips_links(tmp_path, monkeypatch, link, name):
    original = getattr(Path, link)
    monkeypatch.setattr(Path, link, lambda p: p == tmp_path / name or original(p))
    with _runtime_log(tmp_path):
        assert not (tmp_path / "logs").exists()


def test_runtime_log_rotation_and_cleanup(tmp_path):
    logger = logging.getLogger("discord_local_fm")
    before = logger.handlers.copy(), logger.level
    path = tmp_path / "logs/radio.log"
    path.parent.mkdir()
    path.write_bytes(b"x" * (1024 * 1024))
    with _runtime_log(tmp_path):
        logger.info("rotated")
        assert logger.handlers[-1].backupCount == 2
    assert (logger.handlers, logger.level) == before
    assert path.with_suffix(".log.1").stat().st_size == 1024 * 1024
    assert "rotated" in path.read_text(encoding="utf-8")
