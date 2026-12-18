"""Offline, keyboard-first console for the shared radio controller."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from uuid import uuid4

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.events import Resize
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from discord_local_fm.core.controller import RadioController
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


class RadioApp(App[None]):
    """Local preview only; no worker, network client or audio output is started."""

    TITLE = "Discord Local FM"
    BINDINGS = [
        ("left", "focus_queue", "リクエスト"),
        ("right", "focus_controls", "切り替え"),
        ("space", "choose", "決定"),
        ("a", "add", "曲を追加"),
        ("d", "dj", "次のDJ"),
        ("b", "batch", "次のバッチ"),
        ("g", "game", "ゲームモード"),
        ("n", "skip", "次の曲"),
        ("r", "news", "ニュース"),
        ("p", "prebake", "作り置き"),
        ("l", "shows", "保存番組"),
        ("s", "spectrum_toggle", "スペクトラム"),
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
    TrackDialog { align: center middle; background: black 60%; }
    TrackDialog Vertical {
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
        prebake: Callable[[int], Awaitable[ShowManifest]] | None = None,
        list_shows: Callable[[], list[ShowManifest]] | None = None,
        spectrum: Callable[[], str | Text] | None = None,
    ) -> None:
        super().__init__()
        self.live = live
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
            "  p 作り置き  l 保存番組  q 終了",
            id="keys",
        )
        yield Static("キューと設定の変更は終了時に消えます。", id="notice")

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
        queue = tuple((r.request_id, r.mood) for r in self.controller.request_queue)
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
        requests = self.controller.request_queue
        queue.border_title = f"リクエスト  {len(requests)} 件"
        selected = queue.highlighted if preserve else None
        queue.clear_options().add_options(
            ["＋ 曲を追加", *(Text(f"{i:02}  {req.mood}") for i, req in enumerate(requests, 1))]
        )
        queue.highlighted = min(selected if selected is not None else len(requests), len(requests))

    def _sync_controls(self) -> None:
        state = self.controller.get_status()
        dj = self.controller.djs.get(state.active_dj_id)
        tts = "未実行" if state.last_tts_mode == "none" else state.last_tts_mode
        if state.last_tts_rtf is not None:
            tts += f" (RTF {state.last_tts_rtf:.2f})"
        self.query_one("#status", Static).update(
            f"モード {MODES[state.mode]}   GPU {SLOTS[state.active_gpu_slot]}   TTS {tts}"
            f"   バッチ {BATCH_NAMES[state.batch.profile]} {state.batch.tracks_per_batch}曲"
            f"・{state.batch.announcements_per_batch}本"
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
        elif event.option_index <= len(self.controller.request_queue):
            track = self.controller.request_queue[event.option_index - 1]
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
