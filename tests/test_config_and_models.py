"""Baseline tests for config loading, data models, and RadioController."""

from pathlib import Path
import unittest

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
