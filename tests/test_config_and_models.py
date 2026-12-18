"""Baseline tests for config loading, data models, and RadioController."""

import unittest
from pathlib import Path

from discord_local_fm.config import load_app_config, load_dj_personas
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.models import BatchProfile, LyricsMode, RadioMode, TrackRequest

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestConfigAndController(unittest.TestCase):
    def test_load_example_configs(self) -> None:
        cfg = load_app_config(REPO_ROOT / "config.example.toml")
        djs = load_dj_personas(REPO_ROOT / "config/djs.example.toml")

        self.assertEqual(cfg.llm.model, "Qwen4-35B-A3B-Enpitsu-JA-v2.1")
        self.assertEqual(cfg.batch.tracks_per_batch, 2)
        self.assertEqual(cfg.batch.announcements_per_batch, 2)
        self.assertTrue(cfg.mcp.enabled)
        self.assertEqual(set(djs.keys()), {"dj_1", "dj_2", "dj_3"})

    def test_controller_queue_batch_and_gamemode(self) -> None:
        cfg = load_app_config(REPO_ROOT / "config.example.toml")
        djs = load_dj_personas(REPO_ROOT / "config/djs.example.toml")
        ctrl = RadioController(cfg, djs)

        req = TrackRequest(
            request_id="req-1",
            mood="late night synthwave",
            lyrics_mode=LyricsMode.AUTO,
            lyrics_theme="midnight highway drive",
        )
        ctrl.queue_track(req)
        self.assertEqual(ctrl.get_status().queued_requests, 1)

        ctrl.set_batch(BatchProfile.LOW_LOAD)
        self.assertEqual(ctrl.get_status().batch.tracks_per_batch, 4)

        ctrl.set_batch(BatchProfile.CUSTOM, tracks=3, announcements=0)
        self.assertEqual(ctrl.get_status().batch.tracks_per_batch, 3)
        self.assertEqual(ctrl.get_status().batch.announcements_per_batch, 0)

        ctrl.set_gamemode(True, show_id="show_20261217_1300")
        self.assertEqual(ctrl.get_status().mode, RadioMode.GAMEMODE)
        self.assertEqual(ctrl.get_status().active_show_id, "show_20261217_1300")


if __name__ == "__main__":
    unittest.main()


def test_settings_roundtrip(tmp_path):
    import pytest

    from discord_local_fm.config import DiscordConfig, GuildEntry, save_app_config

    path = tmp_path / "config.toml"
    path.write_text(
        '[gpu]\nffmpeg_bin="bin/f.exe"\n[tts]\nirodori_python="py.exe"\n'
        'irodori_infer_py="infer.py"\n', encoding="utf8"
    )
    cfg = load_app_config(path)
    assert cfg.gpu.ffmpeg_bin == tmp_path / "bin/f.exe"
    assert cfg.tts.irodori_python == tmp_path / "py.exe"
    assert cfg.tts.irodori_infer_py == tmp_path / "infer.py"
    ctrl = RadioController(cfg, {})
    ctrl.select_guild(42, '音楽 "FM"')
    ctrl.add_guild(43, "友人")
    ctrl.add_admin_user(2**64 - 1)
    ctrl.set_idle_disconnect(0)
    cfg.tts.full_cfg_scale_speaker = None
    cfg.mcp.auth_token = "private"
    save_app_config(cfg, path)
    raw = path.read_text(encoding="utf8")
    assert raw.count("[[discord.guilds]]") == 2 and "private" not in raw
    assert cfg.mcp.auth_token == "private"
    cfg.mcp.auth_token = ""
    assert load_app_config(path) == cfg
    for invalid in (0, -1, 2**64):
        with pytest.raises(ValueError):
            DiscordConfig(admin_user_ids=[invalid])
        with pytest.raises(ValueError):
            GuildEntry(id=invalid, name="X")
    with pytest.raises(ValueError):
        DiscordConfig(idle_disconnect_sec=3601)
    assert ctrl.remove_guild(42) and cfg.discord.guild_id == 0
    assert ctrl.remove_admin_user(2**64 - 1)
