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


async def test_saved_show_picker_and_duration(controller):
    from discord_local_fm.core.models import ShowManifest
    from discord_local_fm.tui.app import ChoiceDialog

    show = ShowManifest(
        show_id="show_20261218_1149",
        target_minutes=120,
        dj_id="dj_1",
        mood="ピアノ",
    )
    durations = []

    async def bake(minutes):
        durations.append(minutes)
        return show

    app = RadioApp(controller, live=True, prebake=bake, list_shows=lambda: [show])
    async with app.run_test() as pilot:
        await pilot.press("p", "down", "enter")
        await pilot.pause()
        assert durations == [120]
        await pilot.press("p", "escape")
        assert durations == [120]
        await pilot.press("l")
        await pilot.pause()
        assert isinstance(app.screen, ChoiceDialog)
        assert "120分" in str(app.screen.query_one(OptionList).get_option_at_index(0).prompt)
        await pilot.press("enter")
        assert controller.get_status().active_show_id == show.show_id
        assert controller.get_status().mode == RadioMode.GAMEMODE


async def test_spectrum_toggle(controller):
    app = RadioApp(controller, live=True, spectrum=lambda: "▁▃▆")
    async with app.run_test() as pilot:
        await pilot.pause(0.2)
        spectrum = app.query_one("#spectrum", Static)
        assert "▁▃▆" in str(spectrum.render())
        await pilot.press("s")
        assert not spectrum.display
        await pilot.press("s")
        assert spectrum.display


async def test_settings_and_volume(controller, tmp_path):
    from discord_local_fm.config import load_app_config
    from discord_local_fm.tui.app import SettingsDialog

    path = tmp_path / "config.toml"
    controller.select_guild(1, "A")
    controller.add_guild(2, "B")
    app = RadioApp(controller, config_path=path, live=True)
    async with app.run_test() as pilot:
        await pilot.press("+")
        assert controller.state.volume_percent == 80
        await pilot.press("-", "c")
        assert controller.state.volume_percent == 70
        assert isinstance(app.screen, SettingsDialog)
        await pilot.press("enter", "down", "enter", "escape")
        assert load_app_config(path).discord.guild_id == 2
        await pilot.press("down", "enter", "enter", "3", "1", "enter", "escape")
        assert load_app_config(path).discord.admin_user_ids == [31]
        await pilot.press("down", "enter")
        assert load_app_config(path).intel.enabled
        await pilot.press("down", "enter", "down", "enter", "down", "enter")
        await pilot.press("down", "enter", "enter", "down", "enter", "down", "down", "enter")
        await pilot.press("escape")
        saved = load_app_config(path)
        assert saved.gpu.yue2_live and saved.gpu.yue2_policy == "vocals_only"
        assert saved.discord.idle_disconnect_sec == 30
        assert saved.discord.default_volume_percent == 85
        status = str(app.query_one("#status", Static).render())
        assert "音量 85%" in status and "情報 ON" in status
        assert "サーバー A" in status and "次回サーバー B" in status


async def test_settings_intel_corner(controller, tmp_path):
    from discord_local_fm.config import load_app_config
    from discord_local_fm.tui.app import SettingsDialog

    path = tmp_path / "config.toml"
    app = RadioApp(controller, config_path=path, live=True)
    async with app.run_test() as pilot:
        await pilot.press("c", *(["down"] * 8))
        assert isinstance(app.screen, SettingsDialog)
        await pilot.press("enter", "down", "enter")
        await pilot.press("down", "enter", "enter")
        await pilot.press("down", "enter", "down", "down", "down", "down", "enter")
        await pilot.press("down", "enter", "down", "enter")
        saved = load_app_config(path).intel
        assert saved == controller.config.intel
        assert saved.bulletin_mode == "short"
        assert saved.corner_max_weather == 0
        assert saved.corner_max_news == 6
        assert saved.corner_target_parts == 2
        await pilot.press("down", "enter", "enter")
        saved = load_app_config(path).discord
        assert saved == controller.config.discord
        assert saved.fallback_track_order == "random" and saved.fallback_exclude_requests
        assert "ランダム（リクエスト除く）" in dict(app.screen.options())["fallback"]


async def test_launcher_navigation(controller, tmp_path):
    from discord_local_fm.tui.app import GuildDialog, LauncherApp

    app = LauncherApp(controller, config_path=tmp_path / "config.toml")
    async with app.run_test() as pilot:
        await pilot.press("down", "down", "enter")
        assert isinstance(app.screen, GuildDialog)
        await pilot.press("enter", "4", "2", "enter", "a", "enter", "escape")
        assert controller.config.discord.guild_id == 42
        await pilot.press("home", "enter")
    assert app.return_value == "discord"

    app = LauncherApp(controller)
    async with app.run_test() as pilot:
        await pilot.press("down", "enter")
    assert app.return_value == "standalone"

    app = LauncherApp(controller)
    async with app.run_test() as pilot:
        await pilot.press("end", "enter")
    assert app.return_value is None


async def test_tts_toggle_persists(controller, tmp_path):
    from discord_local_fm.config import load_app_config

    path = tmp_path / "config.toml"
    app = RadioApp(controller, config_path=path, live=True)
    async with app.run_test() as pilot:
        await pilot.press("c", "end", "up")
        assert app.screen.options()[13][0] == "tts"
        assert "Turbo (高速)" in dict(app.screen.options())["tts"]
        await pilot.press("enter")
        assert load_app_config(path).tts.prefer_full
        assert "Full (高品位)" in dict(app.screen.options())["tts"]
        await pilot.press("end", "up", "enter")
        assert not load_app_config(path).tts.prefer_full


@pytest.mark.parametrize("key", ["m", "c"])
async def test_reset_mood_and_save(controller, tmp_path, key):
    from discord_local_fm.config import DiscordConfig, load_app_config, save_app_config

    path = tmp_path / "config.toml"
    controller.set_mood("夜のジャズ")
    save_app_config(controller.config, path)
    app = RadioApp(controller, live=True, config_path=path)
    async with app.run_test() as pilot:
        dashboard = app.screen
        await pilot.press(key)
        if key == "m":
            hint = app.screen.query_one("#hint", Static)
            assert "空欄でEnter＝初期設定に戻す" in str(hint.render())
            app.screen.query_one(Input).value = ""
        else:
            menu = app.screen.query_one(OptionList)
            last = menu.get_option_at_index(menu.option_count - 1)
            assert last.id == "reset_mood"
            assert str(last.prompt) == "曲調を初期設定に戻す"
            await pilot.press("end")
        await pilot.press("enter")
        if key == "m":
            assert app.screen is dashboard
        expected = DiscordConfig().default_mood
        assert controller.state.current_mood == controller.config.discord.default_mood == expected
        assert load_app_config(path).discord.default_mood == expected


async def test_standalone_keys(controller, tmp_path):
    from discord_local_fm.config import load_app_config

    path = tmp_path / "config.toml"
    areas = []
    controller.set_intel_enabled(True)
    controller.set_news_handler(lambda category, area: areas.append(area))
    app = RadioApp(controller, live=True, standalone=True, data_dir=tmp_path, config_path=path)
    async with app.run_test() as pilot:
        assert "スタンドアロン｜PCスピーカー再生" in str(app.query_one("#banner", Static).render())
        status = str(app.query_one("#status", Static).render())
        assert "出力 PCスピーカー" in status and "サーバー" not in status
        await pilot.press("m")
        assert app.screen.query_one(Input).value == controller.state.current_mood
        app.screen.query_one(Input).value = "夜のジャズ"
        await pilot.press("enter", "f")
        assert controller.state.current_mood == "夜のジャズ"
        saved = load_app_config(path)
        assert saved.discord.default_mood == "夜のジャズ"
        assert RadioController(saved, {}).state.current_mood == "夜のジャズ"
        track = tmp_path / "tracks" / "test.wav"
        track.parent.mkdir()
        track.write_bytes(b"music")
        controller.record_played_track(track, "Test")
        await pilot.press("f", "w", "x", "enter")
        assert next((tmp_path / "favorites").iterdir()).read_bytes() == b"music"
        assert "地名" in str(app.screen.query_one("#hint", Static).render())
        app.screen.query_one(Input).value = "静岡"
        await pilot.press("enter")
        assert areas == ["静岡"]


async def test_setup_wizard(controller, tmp_path, monkeypatch):
    from discord_local_fm.config import load_app_config
    from discord_local_fm.tui import setup_ui

    hw = setup_ui.probe_hardware(nvidia_smi_output="RTX,12288", ram_mib=32768)
    monkeypatch.setattr(setup_ui, "probe_hardware", lambda: hw)
    path = tmp_path / "config.toml"
    app = setup_ui.SetupWizardApp(controller, path)
    async with app.run_test() as pilot:
        await pilot.press(
            "down", "enter", "down", "enter", "down", "down", "enter", "enter", "enter"
        )
    cfg = load_app_config(path)
    assert not cfg.gpu.yue2_enabled and not cfg.intel.enabled
    assert cfg.llm.backend == "llama_server" and "8B" in cfg.llm.model


async def test_setup_wizard_rustxng_opt_in(controller, tmp_path, monkeypatch):
    from discord_local_fm.config import load_app_config
    from discord_local_fm.tui import setup_ui

    hw = setup_ui.probe_hardware(nvidia_smi_output="RTX,12288", ram_mib=32768)
    monkeypatch.setattr(setup_ui, "probe_hardware", lambda: hw)
    path = tmp_path / "config.toml"
    app = setup_ui.SetupWizardApp(controller, path)
    async with app.run_test() as pilot:
        await pilot.press("enter", "enter", "down", "enter", "enter")
        assert app.screen.plan.install_rustxng and app.screen.plan.enable_intel
        await pilot.press("enter")
    cfg = load_app_config(path)
    assert cfg.intel.enabled


async def test_library_picker(controller, tmp_path):
    from discord_local_fm.core.catalog import record_track_metadata
    from discord_local_fm.core.models import TrackMetadata

    (tmp_path / "tracks").mkdir(exist_ok=True)
    (tmp_path / "tracks" / "one.mp3").write_bytes(b"test")
    record_track_metadata(
        tmp_path, TrackMetadata(filename="one.mp3", title="街", theme="夜風", mood="jazz")
    )

    from discord_local_fm.tui.app import LibraryDialog

    selected = []
    controller.set_library_handler(lambda path, title: selected.append(title))
    controller.queue_track(TrackRequest(request_id="one", mood="ambient"))
    app = RadioApp(controller, data_dir=tmp_path)
    async with app.run_test() as pilot:
        label = str(app.query_one("#queue", OptionList).get_option_at_index(1).prompt)
        assert "待ち" in label and "再生目安" in label
        await pilot.press("k")
        assert isinstance(app.screen, LibraryDialog)
        label = str(app.screen.query_one(OptionList).get_option_at_index(0).prompt)
        assert "夜風" in label and "jazz" in label
        await pilot.press("enter")
        assert selected == ["街"]
