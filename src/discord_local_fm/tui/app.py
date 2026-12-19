"""Offline, keyboard-first console for the shared radio controller."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal
from uuid import uuid4

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.events import Resize
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from discord_local_fm.config import recommended_yue2_reserve_sec, save_app_config
from discord_local_fm.core.controller import RadioController, format_eta
from discord_local_fm.core.models import (
    BatchProfile,
    BatchSettings,
    GpuSlot,
    RadioMode,
    ShowManifest,
    TrackRequest,
)

BATCH_NAMES = {
    BatchProfile.RESPONSIVE: "即応",
    BatchProfile.BALANCED: "標準",
    BatchProfile.LOW_LOAD: "低負荷",
    BatchProfile.CUSTOM: "カスタム",
}
MODES = {
    RadioMode.GAMEMODE: "ゲーム",
    RadioMode.REALTIME: "通常",
    RadioMode.PREBAKING: "作り置き",
}
SLOTS = {GpuSlot.IDLE: "待機", GpuSlot.MUSIC: "作曲", GpuSlot.LLM: "LLM", GpuSlot.TTS: "TTS"}


class TrackDialog(ModalScreen[str | None]):
    """Keep all dashboard shortcuts inactive while the user types."""

    BINDINGS = [("escape", "dismiss", "戻る")]

    def __init__(self, duration: int) -> None:
        super().__init__()
        self.duration = duration

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"曲を追加  /  インスト・{self.duration}秒")
            yield Input(placeholder="曲調を入力（例：雨の夜のジャズ）", max_length=160)
            yield Static("Enter 追加    Esc キャンセル", id="hint")

    @on(Input.Submitted)
    def submit_mood(self, event: Input.Submitted) -> None:
        mood = event.value.strip()
        if mood:
            self.dismiss(mood)
        else:
            self.query_one("#hint", Static).update("曲調を入力してください    Esc キャンセル")


class StationInput(ModalScreen[None]):
    BINDINGS = [("escape", "dismiss", "戻る")]

    def __init__(
        self, controller: RadioController, config_path: Path | None = None, *, weather: bool = False
    ) -> None:
        super().__init__()
        self.controller = controller
        self.config_path = config_path
        self.weather = weather

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("地名指定天気（例：静岡・那覇・札幌）" if self.weather else "曲調を変更")
            yield Input(value="" if self.weather else self.controller.state.current_mood)
            hint = (
                "Enter 決定    Esc キャンセル"
                if self.weather
                else "Enter 決定    空欄でEnter＝初期設定に戻す    Esc キャンセル"
            )
            yield Static(hint, id="hint", markup=False)

    @on(Input.Submitted)
    def submit(self, event: Input.Submitted) -> None:
        value = event.value.strip()
        try:
            if self.weather:
                if not value:
                    raise ValueError("地名を入力してください（例：静岡）")
                queued = self.controller.trigger_news(area=value)
                message = f"{value}の天気を予約しました。" if queued else "ニュース取得は無効です。"
            else:
                if value:
                    message = f"曲調を「{self.controller.set_mood(value)}」に変更しました。"
                else:
                    self.controller.reset_mood()
                    message = "曲調を初期設定に戻しました。"
                if self.config_path is not None:
                    try:
                        save_app_config(self.controller.config, self.config_path)
                    except (OSError, ValueError):
                        message += "保存失敗。変更はメモリ上のみ有効です。"
        except ValueError as exc:
            self.query_one("#hint", Static).update(str(exc))
            return
        self.app.notify(message, markup=False)
        self.dismiss()


class ChoiceDialog(ModalScreen[str | None]):
    """Arrow-key picker shared by the duration and saved-show menus."""

    BINDINGS = [("escape", "dismiss", "戻る"), ("space", "choose", "決定")]

    def __init__(self, title: str, choices: list[tuple[str, str]]) -> None:
        super().__init__()
        self.prompt = title
        self.choices = choices

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self.prompt, markup=False)
            yield OptionList(*(Option(Text(label), id=key) for key, label in self.choices))
            yield Static("↑↓ 選択    Enter 決定    Esc 戻る")

    def on_mount(self) -> None:
        self.query_one(OptionList).focus()

    def action_choose(self) -> None:
        self.query_one(OptionList).action_select()

    @on(OptionList.OptionSelected)
    def select_choice(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option_id)


class LibraryDialog(ChoiceDialog):
    """Pick a stable filename even when new tracks arrive."""


class RadioApp(App[None]):
    """Shared dashboard for local preview and live services."""

    TITLE = "Discord Local FM"
    BINDINGS = [
        ("k", "library", "過去曲"),
        ("left", "focus_queue", "リクエスト"),
        ("right", "focus_controls", "切り替え"),
        ("space", "choose", "決定"),
        ("m", "mood", "曲調"),
        ("f", "favorite", "保存"),
        ("w", "weather_area", "地名天気"),
        ("a", "add", "曲を追加"),
        ("d", "dj", "次のDJ"),
        ("b", "batch", "次のバッチ"),
        ("g", "game", "ゲームモード"),
        ("n", "skip", "次の曲"),
        ("r", "news", "ニュース"),
        ("p", "prebake", "作り置き"),
        ("l", "shows", "保存番組"),
        ("s", "spectrum_toggle", "スペクトラム"),
        ("plus,equals", "volume(10)", "音量＋"),
        ("minus", "volume(-10)", "音量－"),
        ("c", "settings", "設定"),
        ("q", "quit", "終了"),
    ]
    CSS = """
    Screen { background: #101922; color: #edf3ff; }
    Static { height: auto; padding: 0 1; }
    #banner { background: #82e1c5; color: #0f2024; text-style: bold; }
    #status { background: #203348; }
    #station { color: #b9cde2; max-height: 3; }
    #keys { color: #82e1c5; }
    #notice { color: #b9cde2; }
    OptionList { width: 1fr; height: 1fr; border: round #4b647a; background: #15222f; }
    OptionList:focus { border: round #82e1c5; border-title-color: #82e1c5; }
    OptionList:focus > .option-list--option-highlighted {
        background: #245b61; color: white; text-style: bold;
    }
    #panels.compact { layout: vertical; }
    TrackDialog, StationInput { align: center middle; background: black 60%; }
    TrackDialog Vertical, StationInput Vertical {
        width: 58; max-width: 98%; height: auto; padding: 1;
        border: round #82e1c5; background: #15222f;
    }
    ChoiceDialog { align: center middle; background: black 60%; }
    ChoiceDialog Vertical {
        width: 78; max-width: 98%; height: 15; max-height: 95%;
        padding: 1; border: round #82e1c5; background: #15222f;
    }
    ChoiceDialog OptionList { width: 1fr; }
    #spectrum { color: #82e1c5; }
    TrackDialog #hint { color: #82e1c5; }
    """

    def __init__(
        self,
        controller: RadioController,
        *,
        live: bool = False,
        standalone: bool = False,
        data_dir: Path | None = None,
        config_path: Path | None = None,
        prebake: Callable[[int], Awaitable[ShowManifest]] | None = None,
        list_shows: Callable[[], list[ShowManifest]] | None = None,
        spectrum: Callable[[], str | Text] | None = None,
    ) -> None:
        super().__init__()
        self.live = live
        self.standalone = standalone
        self.data_dir = data_dir
        self._startup_guild_id = controller.config.discord.guild_id
        self._startup_label = _guild_label(controller)
        self.config_path = config_path
        self.prebake = prebake
        self.list_shows = list_shows
        self.spectrum = spectrum
        self._show_spectrum = spectrum is not None
        self._snapshot: tuple | None = None
        self.controller = controller
        self.presets = {
            p: BatchSettings.from_profile(p) for p in BatchProfile if p != BatchProfile.CUSTOM
        }
        initial = controller.get_status().batch
        if initial.profile == BatchProfile.CUSTOM:
            self.presets[initial.profile] = initial.model_copy()

    def compose(self) -> ComposeResult:
        state = "サービス操作モード" if self.live else "オフライン｜生成・再生なし"
        if self.standalone:
            state = "スタンドアロン｜PCスピーカー再生"
        yield Static(f"Discord Local FM     {state}", id="banner")
        yield Static(id="status", markup=False)
        yield Static(id="station", markup=False)
        if self.spectrum is not None:
            yield Static(id="spectrum", markup=False)
        with Horizontal(id="panels"):
            yield OptionList("＋ 曲を追加", id="queue")
            yield OptionList(id="controls")
        yield Static(
            "←→ 移動  ↑↓ 選択  Enter 決定  a 曲追加  d DJ  b バッチ  g ゲーム"
            "  n スキップ  r ニュース  m 曲調  f 保存  k 過去曲  w 地名天気"
            "  p 作り置き  l 保存番組  c 設定  +/- 音量  s ビジュアライザ  q 終了",
            id="keys",
        )
        yield Static(
            "設定画面の変更は自動保存されます。"
            if self.config_path
            else "キューと設定の変更は終了時に消えます。",
            id="notice",
        )

    def on_mount(self) -> None:
        self.query_one("#controls", OptionList).border_title = "切り替え"
        self._sync_queue()
        self._sync_controls()
        self.action_focus_queue()
        if self.live:
            self.set_interval(0.5, self._refresh_shared)
        if self.spectrum is not None:
            self.set_interval(0.125, self._refresh_spectrum)

    def _refresh_spectrum(self) -> None:
        if self.spectrum is not None and self._show_spectrum:
            if not isinstance(self.screen, ModalScreen):
                self.query_one("#spectrum", Static).update(self.spectrum())

    def action_spectrum_toggle(self) -> None:
        if self.spectrum is not None:
            self._show_spectrum = not self._show_spectrum
            self.query_one("#spectrum", Static).display = self._show_spectrum

    def _refresh_shared(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        status = self.controller.get_status()
        queue = tuple(self.controller.get_request_progress())
        djs = tuple((k, v.name) for k, v in self.controller.djs.items())
        snapshot = (queue, status.model_dump_json(), djs)
        if snapshot != self._snapshot:
            if self._snapshot is None or queue != self._snapshot[0]:
                self._sync_queue(preserve=True)
            self._sync_controls()
            self._snapshot = snapshot

    def on_resize(self, event: Resize) -> None:
        self.query_one("#panels").set_class(event.size.width < 72, "compact")

    def _sync_queue(self, *, preserve: bool = False) -> None:
        queue = self.query_one("#queue", OptionList)
        requests = self.controller.get_request_progress()
        self._displayed_requests = requests
        labels = {
            "playing": "▶ 再生中",
            "ready": "✅ 作成完了",
            "generating": "⚙ 生成中",
            "queued": "⏳ 待ち",
        }

        def label(req):
            theme = f" / {req.title}" if req.title != req.mood[:100] else ""
            eta = "現在" if req.status == "playing" else format_eta(req.estimated_wait_sec)
            return Text(f"{labels[req.status]} 再生目安：{eta}  {req.mood}{theme}")

        queue.border_title = f"リクエスト  {len(requests)} 件"
        selected = queue.highlighted if preserve else None
        queue.clear_options().add_options(["＋ 曲を追加", *(label(req) for req in requests)])
        queue.highlighted = min(selected if selected is not None else len(requests), len(requests))

    def _sync_controls(self) -> None:
        state = self.controller.get_status()
        dj = self.controller.djs.get(state.active_dj_id)
        tts = "未実行" if state.last_tts_mode == "none" else state.last_tts_mode
        if state.last_tts_rtf is not None:
            tts += f" (RTF {state.last_tts_rtf:.2f})"
        target = _guild_label(self.controller)
        if self.live and self._startup_guild_id != self.controller.config.discord.guild_id:
            target = f"{self._startup_label}   次回サーバー {target}"
        self.query_one("#status", Static).update(
            f"モード {MODES[state.mode]}   GPU {SLOTS[state.active_gpu_slot]}   TTS {tts}"
            f"   バッチ {BATCH_NAMES[state.batch.profile]} {state.batch.tracks_per_batch}曲"
            f"・{state.batch.announcements_per_batch}本"
            f"\n音量 {state.volume_percent}%   情報 {_on_off(self.controller.config.intel.enabled)}"
            + ("   出力 PCスピーカー" if self.standalone else f"   サーバー {target}")
        )
        self.query_one("#station", Static).update(
            f"DJ    {dj.name if dj else '未設定'}\n曲調  {state.current_mood}"
            + (f"\n再生  {state.current_track_title or '待機'}" if self.live else "")
        )
        if state.batch.profile == BatchProfile.CUSTOM:
            self.presets[state.batch.profile] = state.batch.model_copy()
        controls = self.query_one("#controls", OptionList)
        index = controls.highlighted
        game = "ON" if state.mode == RadioMode.GAMEMODE else "OFF"
        controls.clear_options().add_options([Option(f"ゲームモード  {game}", id="game"), None])
        for profile, preset in self.presets.items():
            mark = "●" if profile == state.batch.profile else "○"
            controls.add_option(
                Option(
                    f"{mark} {BATCH_NAMES[profile]}  {preset.tracks_per_batch}曲"
                    f" / アナウンス{preset.announcements_per_batch}本",
                    id=f"batch:{profile}",
                )
            )
        controls.add_option(None)
        for dj_id, persona in self.controller.djs.items():
            mark = "●" if dj_id == state.active_dj_id else "○"
            controls.add_option(Option(Text(f"{mark} DJ  {persona.name}"), id=f"dj:{dj_id}"))
        controls.highlighted = index or 0

    def action_volume(self, delta: int) -> None:
        self.controller.set_volume(delta=delta)
        self._sync_controls()

    def action_settings(self) -> None:
        self.push_screen(
            SettingsDialog(self.controller, self.config_path, live=self.live),
            lambda _: self._sync_controls(),
        )

    def action_library(self) -> None:
        root = self.data_dir or self.controller.data_dir
        tracks = self.controller.list_library_tracks(data_dir=root)
        if not tracks:
            self.notify("過去曲がありません。")
            return

        def reserve(key: str | None) -> None:
            if key is None:
                return
            try:
                meta = self.controller.queue_library_track(tracks[int(key)].filename, data_dir=root)
            except ValueError:
                self.notify("予約できません。放送状態と曲を確認してください。")
                return
            self.notify(
                f"「{meta.title}」を予約しました（再生目安：{self.controller.library_eta()}）。",
                markup=False,
            )

        choices = [
            (str(i), f"{m.title}（お題：{m.theme or 'なし'}） / 曲調：{m.mood}")
            for i, m in enumerate(tracks)
        ]
        self.push_screen(LibraryDialog("過去曲", choices), reserve)

    def action_focus_queue(self) -> None:
        self.query_one("#queue").focus()

    def action_focus_controls(self) -> None:
        self.query_one("#controls").focus()

    def action_choose(self) -> None:
        if isinstance(self.focused, OptionList):
            self.focused.action_select()

    @on(OptionList.OptionSelected, "#queue")
    def select_track(self, event: OptionList.OptionSelected) -> None:
        if event.option_index == 0:
            self.action_add()
        elif event.option_index <= len(self._displayed_requests):
            track = self._displayed_requests[event.option_index - 1]
            self.notify(f"{track.mood}\n{track.duration_sec}秒 / {track.requester}", markup=False)

    @on(OptionList.OptionSelected, "#controls")
    def select_setting(self, event: OptionList.OptionSelected) -> None:
        kind, _, value = (event.option_id or "").partition(":")
        if kind == "game":
            self.action_game()
        elif kind == "batch":
            self._choose_batch(BatchProfile(value))
        elif kind == "dj":
            self.controller.set_dj(value)
            self._sync_controls()

    def action_game(self) -> None:
        self.controller.set_gamemode(self.controller.get_status().mode != RadioMode.GAMEMODE)
        self._sync_controls()

    def _choose_batch(self, profile: BatchProfile) -> None:
        preset = self.presets[profile]
        self.controller.set_batch(profile, preset.tracks_per_batch, preset.announcements_per_batch)
        self._sync_controls()

    def action_batch(self) -> None:
        profiles = list(self.presets)
        active = self.controller.get_status().batch.profile
        current = profiles.index(active) if active in profiles else -1
        self._choose_batch(profiles[(current + 1) % len(profiles)])

    def action_dj(self) -> None:
        ids = list(self.controller.djs)
        if ids:
            current = ids.index(self.controller.get_status().active_dj_id)
            self.controller.set_dj(ids[(current + 1) % len(ids)])
            self._sync_controls()

    def action_skip(self) -> None:
        if not self.controller.skip_track():
            self.notify("スキップできる再生はありません。")

    def action_mood(self) -> None:
        self.push_screen(StationInput(self.controller, self.config_path))

    def action_weather_area(self) -> None:
        self.push_screen(StationInput(self.controller, weather=True))

    def action_favorite(self) -> None:
        try:
            saved = self.controller.save_favorite(data_dir=self.data_dir or Path("data"))
        except ValueError as exc:
            self.notify(str(exc), markup=False)
        except OSError:
            self.notify("お気に入りを保存できませんでした。", severity="warning")
        else:
            self.notify(f"「{saved.title}」をお気に入り保存しました", markup=False)

    def action_news(self) -> None:
        if not self.controller.trigger_news():
            self.notify("ニュース取得は無効です。")
        else:
            self.notify("ニュース枠を予約しました。")

    def action_shows(self) -> None:
        if self.controller.get_status().mode == RadioMode.PREBAKING:
            self.notify("作り置きが完了してから保存番組を選んでください。", severity="warning")
            return
        if self.list_shows is None:
            self.notify("保存番組の再生はサービス操作モードで使えます。")
            return
        self.run_worker(self._open_shows(), name="show-list", exclusive=True, group="show-list")

    async def _open_shows(self) -> None:
        assert self.list_shows is not None
        try:
            shows = await asyncio.to_thread(self.list_shows)
        except (OSError, ValueError):
            self.notify("保存番組の一覧を読み込めませんでした。", severity="warning")
            return
        if not shows:
            self.notify("保存番組はありません。p キーで作り置きできます。")
            return
        choices = []
        for show in shows:
            title = next((s.title for s in show.segments if s.kind == "track" and s.title), "")
            label = " ".join((title or show.mood).split())[:48]
            stamp = show.created_at.strftime("%m/%d %H:%M")
            choices.append((show.show_id, f"{stamp}  約{show.target_minutes}分  {label}"))
        if not isinstance(self.screen, ModalScreen):
            self.push_screen(ChoiceDialog("保存番組をゲームモードで流す", choices), self._play_show)

    def _play_show(self, show_id: str | None) -> None:
        if show_id and self.controller.get_status().mode == RadioMode.PREBAKING:
            self.notify("作り置きが完了してから保存番組を選んでください。", severity="warning")
            return
        if show_id:
            self.controller.set_gamemode(True, show_id=show_id)
            self._sync_controls()
            self.notify("保存番組を選びました。", markup=False)

    def action_prebake(self) -> None:
        if self.prebake is None:
            self.notify("作り置きはサービス操作モードで使えます。")
            return
        if self.controller.get_status().mode == RadioMode.GAMEMODE:
            self.notify("先にゲームモードを解除してください。", severity="warning")
            return
        if self.controller.get_status().mode == RadioMode.PREBAKING or any(
            worker.name == "prebake" for worker in self.workers
        ):
            self.notify("作り置きを生成中です。")
            return
        self.push_screen(
            ChoiceDialog(
                "番組の長さを選ぶ",
                [(str(minutes), f"{minutes}分の番組") for minutes in (60, 120, 180)],
            ),
            self._begin_bake,
        )

    def _begin_bake(self, minutes: str | None) -> None:
        if minutes is not None:
            self.run_worker(self._bake(int(minutes)), name="prebake")

    async def _bake(self, minutes: int) -> None:
        assert self.prebake is not None
        try:
            manifest = await self.prebake(minutes)
        except Exception:
            self.notify(
                "作り置きに失敗しました。エンジン設定を確認してください。", severity="error"
            )
        else:
            self.notify(f"作り置き完了: {manifest.show_id}", markup=False)

    def action_add(self) -> None:
        self.push_screen(
            TrackDialog(self.controller.config.discord.default_track_duration), self._enqueue
        )

    def _enqueue(self, mood: str | None) -> None:
        if mood is None:
            return
        try:
            self.controller.queue_track(
                TrackRequest(
                    request_id=uuid4().hex,
                    mood=mood,
                    requester="TUI",
                    duration_sec=self.controller.config.discord.default_track_duration,
                )
            )
        except ValueError:
            self.notify("リクエストキューが満杯です。", severity="warning")
            return
        self._sync_queue()
        self.action_focus_queue()


def _on_off(enabled: bool) -> str:
    return "ON" if enabled else "OFF"


def _guild_label(controller: RadioController) -> str:
    cfg = controller.config.discord
    for guild in cfg.guilds:
        if guild.id == cfg.guild_id:
            return f"{guild.name} ({guild.id})"
    return str(cfg.guild_id or "未設定")


class RegistrationDialog(ModalScreen[tuple[int, str] | None]):
    BINDINGS = [("escape", "dismiss", "戻る")]
    DEFAULT_CSS = """
    RegistrationDialog { align: center middle; }
    RegistrationDialog Vertical {
        width: 60; max-width: 98%; height: auto; padding: 1;
        background: #15222f; border: round #82e1c5;
    }
    """

    def __init__(self, guild: bool):
        super().__init__()
        self.guild = guild

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("サーバー登録・切替" if self.guild else "ホスト管理者の登録")
            yield Input(
                placeholder="サーバーID" if self.guild else "ユーザーID",
                id="discord-id",
                max_length=20,
            )
            if self.guild:
                yield Input(placeholder="サーバー名", id="guild-name", max_length=80)
            yield Static("Enter 次へ・登録    Esc キャンセル", id="hint")

    @on(Input.Submitted)
    def submit(self, event: Input.Submitted) -> None:
        value = self.query_one("#discord-id", Input).value.strip()
        if not value.isdecimal() or not 0 < int(value) < 2**64:
            self.query_one("#hint", Static).update("正しい Discord ID を入力してください")
            self.query_one("#discord-id").focus()
            return
        name = ""
        if self.guild:
            field = self.query_one("#guild-name", Input)
            name = field.value.strip()
            if not name:
                field.focus()
                return
        self.dismiss((int(value), name))


class ConfigDialog(ModalScreen[None]):
    BINDINGS = [("escape", "dismiss", "戻る")]
    DEFAULT_CSS = """
    ConfigDialog { align: center middle; background: black 60%; }
    ConfigDialog Vertical {
        width: 82; max-width: 98%; height: 20; max-height: 98%;
        padding: 1; border: round #82e1c5; background: #15222f;
    }
    ConfigDialog OptionList { width: 1fr; height: 1fr; }
    """
    heading = "放送設定"

    def __init__(
        self, controller: RadioController, config_path: Path | None = None, *, live: bool = False
    ):
        super().__init__()
        self.controller = controller
        self.config_path = config_path
        self.live = live

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self.heading)
            yield OptionList()
            yield Static("↑↓ 選択    Enter 変更    Esc 戻る", id="feedback", markup=False)

    def options(self) -> list[tuple[str, str]]:
        raise NotImplementedError

    def on_mount(self) -> None:
        self.reload_menu()
        self.query_one(OptionList).focus()

    def reload_menu(self, result=None) -> None:
        menu = self.query_one(OptionList)
        index = menu.highlighted or 0
        menu.clear_options().add_options(
            Option(Text(label), id=key) for key, label in self.options()
        )
        menu.highlighted = min(index, menu.option_count - 1)

    def save(self, *, switched: bool = False) -> None:
        self.reload_menu()
        feedback = self.query_one("#feedback", Static)
        if self.config_path is None:
            feedback.update("このセッションのみ変更しました。Esc 戻る")
            return
        try:
            save_app_config(self.controller.config, self.config_path)
        except (OSError, ValueError):
            feedback.update("保存失敗。変更はメモリ上のみ有効です。")
            return
        message = "保存しました。"
        if switched and self.live:
            message += "次回再起動で新サーバーに接続します"
            self.notify(message)
        feedback.update(message + "    Esc 戻る")


class GuildDialog(ConfigDialog):
    heading = "接続サーバー    ● 選択中"

    def options(self):
        cfg = self.controller.config.discord
        names = {g.id: g.name for g in cfg.guilds}
        if cfg.guild_id:
            names.setdefault(cfg.guild_id, "現在のサーバー")
        return (
            [
                (str(uid), f"{'●' if uid == cfg.guild_id else '○'} {name} ({uid})")
                for uid, name in names.items()
            ]
            + [("add", "＋ 新規登録・名前更新")]
            + [(f"remove:{uid}", f"削除  {name} ({uid})") for uid, name in names.items()]
        )

    @on(OptionList.OptionSelected)
    def choose(self, event: OptionList.OptionSelected) -> None:
        key = event.option_id
        if key == "add":
            self.app.push_screen(RegistrationDialog(True), self.register)
        elif key.startswith("remove:"):
            self.controller.remove_guild(int(key.split(":")[1]))
            self.save()
        else:
            self.register((int(key), ""))

    def register(self, result) -> None:
        if result:
            uid, name = result
            changed = uid != self.controller.config.discord.guild_id
            self.controller.select_guild(uid, name or None)
            self.save(switched=changed)


class AdminDialog(ConfigDialog):
    heading = "ホスト管理者    登録すると放送の管理操作が可能になります"

    def options(self):
        return [("add", "＋ ユーザーID を登録")] + [
            (str(uid), f"削除  {uid}") for uid in self.controller.config.discord.admin_user_ids
        ]

    @on(OptionList.OptionSelected)
    def choose(self, event: OptionList.OptionSelected) -> None:
        if event.option_id == "add":
            self.app.push_screen(RegistrationDialog(False), self.register)
        else:
            self.controller.remove_admin_user(int(event.option_id))
            self.save()

    def register(self, result) -> None:
        if result:
            self.controller.add_admin_user(result[0])
            self.save()


class SettingsDialog(ConfigDialog):
    _modes = {"corner": "たっぷり要約 (corner)", "short": "短い速報 (short)"}
    _parts = {
        1: "1 (短め)", 2: "2 (コンパクト)", 3: "3 (約2分)",
        4: "4 (長め)", 5: "5 (約3分・推奨)", 6: "6 (たっぷり)",
    }
    _fallback = {
        ("random", True): "ランダム（リクエスト除く）",
        ("random", False): "ランダム（全過去曲）",
        ("sequential", True): "順番どおり（リクエスト除く）",
        ("sequential", False): "順番どおり",
    }

    def options(self):
        cfg = self.controller.config
        gpu, discord = cfg.gpu, cfg.discord
        tts_mode = "Full (高品位)" if cfg.tts.prefer_full else "Turbo (高速)"
        idle = discord.idle_disconnect_sec
        estimate = recommended_yue2_reserve_sec(
            gpu.ace_estimated_sec_per_min,
            gpu.yue2_estimated_sec_per_min,
            discord.default_track_duration,
        )
        return [
            ("guild", f"接続サーバー  {_guild_label(self.controller)}"),
            ("admin", f"ホスト管理者  {len(discord.admin_user_ids)}人"),
            ("intel", f"ニュース・天気・交通  {_on_off(cfg.intel.enabled)}"),
            (
                "live",
                f"YuE2 ライブ使用  {_on_off(gpu.yue2_live)}"
                + ("" if gpu.yue2_enabled else "（本体無効）"),
            ),
            ("policy", f"YuE2 ポリシー  {gpu.yue2_policy}"),
            ("idle", f"無人 VC 自動退出  {str(idle) + '秒' if idle else '無効'}"),
            ("volume", f"初期音量  {discord.default_volume_percent}%"),
            ("estimate", f"YuE2 予備時間 {gpu.yue2_live_reserve_sec:g}秒 ／ 推奨 {estimate:.1f}秒"),
            ("mode", f"ニュース形式  {self._modes[cfg.intel.bulletin_mode]}"),
            ("weather", f"天気の地点数  {cfg.intel.corner_max_weather} 都市"),
            ("news", f"ニュース件数  {cfg.intel.corner_max_news} 件"),
            ("parts", f"コーナー長さ  {self._parts[cfg.intel.corner_target_parts]}"),
            ("fallback", "待機・起動時の過去曲  " + self._fallback[
                discord.fallback_track_order, discord.fallback_exclude_requests
            ]),
            ("tts", f"TTS 優先モード  {tts_mode}"),
            ("reset_mood", "曲調を初期設定に戻す"),
        ]

    @on(OptionList.OptionSelected)
    def choose(self, event: OptionList.OptionSelected) -> None:
        key = event.option_id
        ctrl = self.controller
        if key in ("guild", "admin"):
            dialog = GuildDialog if key == "guild" else AdminDialog
            self.app.push_screen(dialog(ctrl, self.config_path, live=self.live), self.reload_menu)
            return
        if key == "intel":
            ctrl.set_intel_enabled(not ctrl.config.intel.enabled)
        elif key == "tts":
            ctrl.set_tts_prefer_full(not ctrl.config.tts.prefer_full)
        elif key == "reset_mood":
            ctrl.reset_mood()
        elif key == "live":
            ctrl.set_yue2_live(not ctrl.config.gpu.yue2_live)
        else:
            if key == "policy":
                choices = [(p, p) for p in ("alternate", "vocals_only", "always")]
            elif key == "idle":
                choices = [(str(n), f"{n}秒" if n else "無効") for n in (30, 60, 180, 0)]
            elif key == "volume":
                choices = [(str(n), f"{n}%") for n in (50, 70, 85, 100)]
            elif key == "mode":
                choices = list(self._modes.items())
            elif key == "weather":
                choices = [(str(n), f"{n} 都市") for n in (0, 1, 2, 3, 5)]
            elif key == "news":
                choices = [(str(n), f"{n} 件") for n in (0, 1, 2, 4, 6)]
            elif key == "fallback":
                choices = [(str(i), label) for i, label in enumerate(self._fallback.values())]
            elif key == "parts":
                choices = [(str(n), label) for n, label in self._parts.items()]
            else:
                choices = [("apply", "推奨値を適用")]
            self.app.push_screen(
                ChoiceDialog(event.option.prompt.plain, choices),
                lambda value: self.apply_choice(key, value),
            )
            return
        self.save()

    def apply_choice(self, key, value):
        if value is None:
            return
        if key == "policy":
            self.controller.set_yue2_policy(value)
        elif key == "idle":
            self.controller.set_idle_disconnect(int(value))
        elif key == "volume":
            self.controller.set_default_volume(int(value))
        elif key == "mode":
            self.controller.set_intel_corner(mode=value)
        elif key == "weather":
            self.controller.set_intel_corner(weather_count=int(value))
        elif key == "news":
            self.controller.set_intel_corner(news_count=int(value))
        elif key == "parts":
            self.controller.set_intel_corner(target_parts=int(value))
        elif key == "fallback":
            order, exclude = list(self._fallback)[int(value)]
            self.controller.set_fallback_playback(order=order, exclude_requests=exclude)
        else:
            self.controller.apply_yue2_reserve()
        self.save()


class LauncherApp(App[Literal["discord", "standalone"] | None]):
    TITLE = "Discord Local FM"
    CSS = (
        RadioApp.CSS
        + """
    LauncherApp Screen { align: center middle; }
    #launcher { width: 78; max-width: 98%; height: 19; max-height: 98%; }
    """
    )

    def __init__(self, controller: RadioController, config_path: Path | None = None):
        super().__init__()
        self.controller = controller
        self.config_path = config_path

    def compose(self) -> ComposeResult:
        with Vertical(id="launcher"):
            yield Static("Discord Local FM    ／    開局メニュー", id="banner")
            yield OptionList(
                Option(Text(""), id="start"),
                Option("▶ スタンドアロン再生（PCスピーカー・Discord不要）", id="standalone"),
                Option("⇄ 接続サーバーを切り替え・登録", id="guild"),
                Option("★ ホスト管理者 ID を登録・管理", id="admin"),
                Option("⚙ 放送設定を変更（音量・ニュース・YuE2・自動退出）", id="settings"),
                Option("⬇ 自動セットアップ・モデル更新ウィザード", id="setup"),
                Option("↻ コンポーネント更新チェック", id="updates"),
                Option("✕ 終了", id="quit"),
                id="launch-menu",
            )
            yield Static("↑↓ 選択    Enter 決定    Esc 戻る", id="keys")

    def on_mount(self):
        self.refresh_target()
        self.query_one(OptionList).focus()

    def refresh_target(self, result=None):
        label = f"▶ Discord FM を開局（{_guild_label(self.controller)}）"
        self.query_one(OptionList).replace_option_prompt("start", Text(label))

    @on(OptionList.OptionSelected, "#launch-menu")
    def launch(self, event: OptionList.OptionSelected):
        key = event.option_id
        if key in ("setup", "updates"):
            from discord_local_fm.tui.setup_ui import SetupScreen

            self.push_screen(
                SetupScreen(
                    self.controller, self.config_path or Path("config.toml"), check=key == "updates"
                ),
                self.refresh_target,
            )
        elif key in ("start", "standalone", "quit"):
            self.exit({"start": "discord", "standalone": "standalone"}.get(key))
        else:
            dialog = {"guild": GuildDialog, "admin": AdminDialog, "settings": SettingsDialog}[key]
            self.push_screen(dialog(self.controller, self.config_path), self.refresh_target)
