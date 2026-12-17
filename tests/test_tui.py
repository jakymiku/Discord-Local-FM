"""Exercise the real keyboard paths with Textual's headless driver."""

from pathlib import Path

import pytest
from textual.widgets import Input, OptionList, Static

from discord_local_fm.config import AppConfig, load_dj_personas
from discord_local_fm.core.controller import RadioController
from discord_local_fm.core.models import BatchProfile, BatchSettings, RadioMode, TrackRequest
from discord_local_fm.tui.app import RadioApp, TrackDialog


@pytest.fixture
def controller() -> RadioController:
    config = AppConfig()
    config.discord.default_track_duration = 90
    djs = load_dj_personas(Path(__file__).resolve().parents[1] / "config/djs.example.toml")
    return RadioController(config, djs)


async def test_dashboard_shortcuts(controller: RadioController) -> None:
    app = RadioApp(controller)
    async with app.run_test() as pilot:
        assert "オフライン" in str(app.query_one("#banner", Static).render())
        await pilot.press("g", "b", "d")
        state = controller.get_status()
        assert state.mode == RadioMode.GAMEMODE
        assert state.batch == BatchSettings.from_profile(BatchProfile.LOW_LOAD)
        assert state.active_dj_id == "dj_2"
        assert "低負荷" in str(app.query_one("#status", Static).render())
        assert controller.djs["dj_2"].name in str(app.query_one("#station", Static).render())
        await pilot.press("g", "b", "d", "d")
        assert controller.get_status().mode == RadioMode.REALTIME
        assert controller.get_status().batch.profile == BatchProfile.RESPONSIVE
        assert controller.get_status().active_dj_id == "dj_1"
        await pilot.press("q")
        assert not app.is_running


async def test_panel_navigation_and_custom_preset(controller: RadioController) -> None:
    controller.set_batch(BatchProfile.CUSTOM, tracks=9, announcements=0)
    app = RadioApp(controller)
    async with app.run_test(size=(56, 24)) as pilot:
        queue = app.query_one("#queue", OptionList)
        controls = app.query_one("#controls", OptionList)
        assert queue.has_focus
        assert queue.region.bottom <= controls.region.y
        await pilot.press("right", "space")
        assert controls.has_focus
        assert controller.get_status().mode == RadioMode.GAMEMODE
        await pilot.press("down", "enter")
        assert controller.get_status().batch.profile == BatchProfile.RESPONSIVE
        await pilot.press("down", "down", "down", "enter")
        assert controller.get_status().batch == BatchSettings(
            profile=BatchProfile.CUSTOM, tracks_per_batch=9, announcements_per_batch=0
        )
        await pilot.press("end", "up", "enter")
        assert controller.get_status().active_dj_id == "dj_2"
        await pilot.resize_terminal(100, 24)
        await pilot.press("left")
        assert queue.has_focus
        assert queue.region.right <= controls.region.x


async def test_queue_dialog_keeps_shortcuts_local_and_escapes_text(
    controller: RadioController,
) -> None:
    controller.queue_track(TrackRequest(request_id="existing", mood="既存リクエスト"))
    app = RadioApp(controller)
    async with app.run_test() as pilot:
        queue = app.query_one("#queue", OptionList)
        assert "既存リクエスト" in str(queue.get_option_at_index(1).prompt)
        await pilot.press("up", "enter", "space", "enter")
        assert isinstance(app.screen, TrackDialog)
        assert controller.get_status().queued_requests == 1
        await pilot.press("q", "g", "b", "d", "a", "space")
        field = app.screen.query_one(Input)
        assert field.value.strip() == "qgbda"
        field.value = "  [bold]夜のジャズ[/bold]  "
        await pilot.press("enter")
        assert controller.get_status().mode == RadioMode.REALTIME
        assert controller.get_status().batch.profile == BatchProfile.BALANCED
        assert controller.get_status().active_dj_id == "dj_1"
        assert controller.get_status().queued_requests == 2
        req = controller.request_queue[-1]
        assert req.duration_sec == 90
        assert req.mood == "[bold]夜のジャズ[/bold]"
        assert req.mood in str(queue.get_option_at_index(2).prompt)
        assert queue.has_focus and queue.highlighted == 2
        await pilot.press("enter", "a", "j", "escape")
        assert queue.has_focus
        assert controller.get_status().queued_requests == 2
