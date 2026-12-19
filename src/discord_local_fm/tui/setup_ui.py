"""Keyboard setup shared by the standalone and pre-launch screens."""

from pathlib import Path

from textual import on, work
from textual.app import App, ComposeResult
from textual.screen import Screen
from textual.widgets import Input, Log, OptionList, ProgressBar, Static

from discord_local_fm.config import AppConfig
from discord_local_fm.core.controller import RadioController
from discord_local_fm.setup_manager import probe_hardware, recommend_llm_options, recommend_profile


class SetupScreen(Screen[bool]):
    BINDINGS = [("escape", "back", "戻る")]
    DEFAULT_CSS = """
    SetupScreen {padding: 1 2;}
    SetupScreen Static {height:auto;}
    SetupScreen #step {color:$accent; margin:1 0;}
    SetupScreen OptionList {height:auto; max-height: 10;}
    SetupScreen Log {height:1fr;}
    """

    def __init__(self, controller, config_path, *, check=False):
        super().__init__()
        self.ctrl = controller
        self.path = config_path
        self.check = check
        self.spec = probe_hardware()
        self.options = recommend_llm_options(self.spec)
        self.plan = recommend_profile(self.spec, controller.config.discord.default_track_duration)
        self.step = 0
        self.busy = False
        self.token = ""
        self.field = 0

    def compose(self) -> ComposeResult:
        s = self.spec
        yield Static(
            f"{s.gpu_name}   VRAM {s.vram_mib} MiB   RAM {s.ram_mib} MiB"
            f"   CPU {s.cpu_threads} スレッド",
            markup=False,
        )
        yield Static(id="existing", markup=False)
        yield Static(id="step", markup=False)
        yield OptionList()
        yield Input()
        yield ProgressBar(show_eta=False)
        yield Log()

    def on_mount(self):
        try:
            found = self.ctrl.setup_manager(self.path, self.plan).detect_existing(self.ctrl.config)
            self.query_one("#existing", Static).update("検出済み  " + ("・".join(found) or "なし"))
        except (OSError, ValueError):
            self.query_one("#existing", Static).update("導入記録またはパスを確認してください")
        self.query_one(ProgressBar).display = False
        if self.check:
            self.step = 5
            self.execute("check")
        self.show_step()

    def show_step(self):
        t = self.plan.tuning
        policy = "交互" if t.yue2_policy == "alternate" else "歌詞あり優先"
        rows = [
            (
                "1/5 音楽エンジン",
                [
                    f"ACE Music + YuE2（{policy}・自動調整 {t.yue2_live_reserve_sec:.1f} 秒）",
                    "ACE Music のみ（軽量・高速・YuE2未導入）"
                    + (" ★推奨" if self.spec.vram_mib < 7500 else ""),
                ],
            ),
            (
                "2/5 LLM・先頭が推奨",
                [
                    f"{'PolyStrata' if o.backend == 'polystrata' else 'llama.cpp (llama-server)'}"
                    f" / {o.model_name}　{o.reason}"
                    for o in self.options
                ],
            ),
            (
                "3/5 ニュース・天気・交通",
                [
                    "取得する（天気・ニュース本文要約・RustXNGなし）",
                    "取得する＋RustXNGを導入（天気・ニュース＋交通・検索補助 / AGPL-3.0）",
                    "取得しない（音楽と日付・時刻トークのみ・あとからON可）",
                ],
            ),
            ("4/5 Discord", ["スキップ（現在の設定を維持）", "サーバー・管理者・トークンを入力"]),
            (
                "5/5 実行内容",
                [
                    "設定を config.toml に保存",
                    "不足エンジン・モデルをダウンロード / 最新版へ更新して保存",
                    "YuE2 / ACE 実測ベンチマークで秒数を調整して保存",
                    "最初に戻る",
                    "終了",
                ],
            ),
            ("コンポーネント更新チェック", ["戻る"]),
        ]
        title, items = rows[self.step]
        self.query_one("#step", Static).update(title + "    ↑↓ 選択   Enter 決定   Esc 戻る")
        self.query_one(Input).display = False
        menu = self.query_one(OptionList)
        menu.display = True
        menu.clear_options().add_options(items)
        menu.highlighted = 0
        menu.focus()

    def action_back(self):
        if self.busy:
            return
        if self.query_one(Input).display:
            self.query_one(Input).value = ""
        elif self.step in (0, 5):
            self.dismiss(False)
            return
        else:
            self.step -= 1
        self.show_step()

    @on(OptionList.OptionSelected)
    def select(self, event):
        event.stop()
        if self.busy:
            return
        i = event.option_index
        if self.step == 0:
            self.plan.use_yue2 = i == 0
        elif self.step == 1:
            self.plan.llm = self.options[i]
        elif self.step == 2:
            self.plan.enable_intel = i in (0, 1)
            self.plan.install_rustxng = i == 1
        elif self.step == 3 and i:
            self.token = ""
            self.field = 0
            self.prompt_field()
            return
        elif self.step == 3:
            self.plan.guild_id = self.plan.guild_name = self.plan.admin_user_id = None
            self.token = ""
        elif self.step >= 4:
            if self.step == 5 or i == 4:
                self.dismiss(False)
                return
            if i < 3:
                self.execute(["save", "install", "benchmark"][i])
                return
            self.step = -1
        self.step += 1
        self.show_step()

    def prompt_field(self):
        self.query_one(OptionList).display = False
        box = self.query_one(Input)
        box.display = True
        box.value = ""
        box.password = self.field == 3
        label = ["サーバー名", "サーバーID", "管理者ユーザーID", "DISCORD_TOKEN"][self.field]
        self.query_one("#step", Static).update(label + "   空欄で省略・Enter で次へ")
        box.focus()

    @on(Input.Submitted)
    def submit(self, event):
        value = event.value
        if self.field == 0:
            self.plan.guild_name = value or None
        elif self.field == 3:
            self.token = value
        else:
            if value and (not value.isdecimal() or len(value) > 20 or not 0 < int(value) < 2**64):
                self.query_one(Log).write_line("IDは正の整数で入力してください")
                return
            setattr(
                self.plan,
                "guild_id" if self.field == 1 else "admin_user_id",
                int(value) if value else None,
            )
        event.input.value = ""
        self.field += 1
        if self.field == 4:
            self.step = 4
            self.show_step()
        else:
            self.prompt_field()

    @work(exclusive=True)
    async def execute(self, action):
        self.busy = True
        log = self.query_one(Log).write_line
        bar = self.query_one(ProgressBar)
        bar.display = True
        log("処理中…")
        try:
            ok = await self.ctrl.run_setup(
                self.path,
                plan=None if self.check else self.plan,
                action=action,
                token=self.token,
                log=log,
                progress=lambda done, total: bar.update(progress=done, total=total),
            )
            self.token = ""
            if action == "save":
                self.dismiss(True)
            elif action != "check":
                log("設定を保存しました" if ok else "一部失敗。取得済みの設定を保存しました")
        except Exception as exc:
            log(f"失敗 ({type(exc).__name__}) 入力・配布元・エンジン設定を確認してください")
        finally:
            bar.display = False
            self.busy = False


class SetupWizardApp(App[bool]):
    def __init__(
        self, controller: RadioController | None = None, config_path: Path = Path("config.toml")
    ):
        super().__init__()
        self.controller = controller or RadioController(AppConfig(), {})
        self.config_path = config_path

    def on_mount(self):
        self.push_screen(SetupScreen(self.controller, self.config_path), self.exit)
