"""Guild-scoped slash commands for listeners and station managers."""

from __future__ import annotations

import re
from typing import Literal
from uuid import uuid4

import discord
from discord import app_commands

from discord_local_fm.core.controller import format_eta
from discord_local_fm.core.intel_fetcher import clean_text
from discord_local_fm.core.models import BatchProfile, ListenerMail, LyricsMode, TrackRequest

from .discord_radio import RadioBot, reply, request_receipt
from .modals import DJModal, LyricsModal, text

Identifier = app_commands.Range[str, 1, 64]
Mood = app_commands.Range[str, 1, 400]
Category = Literal["weather", "rail", "highway", "general", "game", "tech", "ai"]


def identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValueError("Invalid identifier")
    return value


class DJs(app_commands.Group, name="dj", description="DJの選択と登録"):
    # Discord cannot expose a group and leaf called "dj" at the same path.
    def __init__(self, bot: RadioBot) -> None:
        super().__init__()
        self.bot = bot

    @app_commands.command(description="DJをIDで選択")
    async def select(self, interaction: discord.Interaction, preset: Identifier) -> None:
        if await self.bot.allowed(interaction):
            self.bot.controller.set_dj(identifier(preset))
            await reply(interaction, "DJを変更しました。")

    @app_commands.command(description="カスタムDJをこのセッションに登録")
    @app_commands.describe(preset="DJのID（半角英数字、下線、ハイフン。省略時は自動生成）")
    async def add(self, interaction: discord.Interaction, preset: Identifier | None = None) -> None:
        if await self.bot.allowed(interaction):
            dj_id = identifier(preset) if preset is not None else f"dj_{uuid4().hex[:8]}"
            await interaction.response.send_modal(DJModal(self.bot, interaction, dj_id))


class RadioCommands(app_commands.Group, name="radio", description="ローカルFM局", guild_only=True):
    def __init__(self, bot: RadioBot) -> None:
        super().__init__()
        self.bot = bot
        self.add_command(DJs(bot))

    @app_commands.command(description="参加中の音声チャンネルで放送開始")
    async def join(self, interaction: discord.Interaction) -> None:
        await self.bot.change_voice(interaction, joining=True)

    @app_commands.command(description="放送終了・切断")
    async def leave(self, interaction: discord.Interaction) -> None:
        await self.bot.change_voice(interaction, joining=False)

    @app_commands.command(description="流れている曲（または直前の曲）をDiscordに貼って保存")
    @app_commands.describe(
        back="何曲前を保存するか（0=今の曲、1=1曲前、最大5）",
        public="チャンネルに公開して貼る（falseで自分のみ）",
    )
    @app_commands.checks.cooldown(2, 30)
    async def save(
        self,
        interaction: discord.Interaction,
        back: app_commands.Range[int, 0, 5] = 0,
        public: bool = True,
    ) -> None:
        if not await self.bot.allowed(interaction, listener=True):
            return
        await interaction.response.defer(ephemeral=not public, thinking=True)
        if not await self.bot.allowed(interaction, listener=True):
            return
        try:
            saved = self.bot.controller.save_favorite(
                back=back, data_dir=self.bot.scheduler.data_dir
            )
        except ValueError:
            await reply(interaction, "指定した位置に保存できる曲がありません。")
            return
        except OSError:
            await reply(interaction, "曲を保存できませんでした。")
            return
        await self.bot.send_favorite(interaction, saved, public=public)

    @app_commands.command(description="曲を匿名でリクエスト（曲調・テーマも放送対象）")
    @app_commands.describe(
        mood="希望の曲調",
        lyrics_mode="歌詞なし・おまかせ・自分で入力",
        lyrics_theme="おまかせ歌詞のテーマ",
        duration="長さ（秒）",
    )
    @app_commands.checks.cooldown(2, 30)
    async def queue(
        self,
        interaction: discord.Interaction,
        mood: Mood,
        lyrics_mode: LyricsMode = LyricsMode.INSTRUMENTAL,
        lyrics_theme: Mood | None = None,
        duration: app_commands.Range[int, 30, 600] | None = None,
    ) -> None:
        if not await self.bot.allowed(interaction, listener=True):
            return
        ctrl = self.bot.controller
        request = TrackRequest(
            request_id=uuid4().hex,
            requester="匿名リスナー",
            mood=text(mood, 400),
            lyrics_mode=lyrics_mode,
            lyrics_theme=text(lyrics_theme, 400) if lyrics_theme is not None else None,
            duration_sec=duration
            if duration is not None
            else ctrl.config.discord.default_track_duration,
        )
        if request.lyrics_mode == LyricsMode.CUSTOM:
            await interaction.response.send_modal(LyricsModal(self.bot, interaction, request))
        else:
            ctrl.queue_track(request)
            await reply(interaction, request_receipt(ctrl, request.request_id))

    @app_commands.command(description="過去曲を表示・次の曲として予約")
    @app_commands.checks.cooldown(3, 30)
    async def library(
        self,
        interaction: discord.Interaction,
        pick: app_commands.Range[int, 1, 200] | None = None,
        page: app_commands.Range[int, 1, 50] = 1,
    ) -> None:
        if not await self.bot.allowed(interaction, listener=True):
            return
        ctrl = self.bot.controller
        root = self.bot.scheduler.data_dir

        def safe(value: str) -> str:
            return discord.utils.escape_markdown(clean_text(value, 25))

        if pick is not None:
            try:
                meta = ctrl.queue_library_track(pick, data_dir=root)
            except ValueError:
                await reply(interaction, "予約できません。過去曲一覧を再確認してください。")
                return
            await reply(
                interaction,
                f"過去曲「{safe(meta.title)}」を次の曲として予約しました（再生目安：{ctrl.library_eta()}）。",
            )
            return
        start = (page - 1) * 10
        tracks = ctrl.list_library_tracks(data_dir=root)
        lines = []
        for i, meta in enumerate(tracks[start : start + 10], start + 1):
            theme = f"（お題: {safe(meta.theme)}）" if meta.theme else ""
            lines.append(f"{i}. {safe(meta.title)}{theme} / 曲調: {safe(meta.mood)}")
        lines.append(
            "/radio library pick:番号 で次の曲として再生予約できます。"
            if lines
            else "このページに過去曲はありません。"
        )
        await reply(interaction, "\n".join(lines))

    @app_commands.command(description="リクエスト待ち一覧（先頭10件）")
    async def queue_list(self, interaction: discord.Interaction) -> None:
        if await self.bot.allowed(interaction, listener=True):
            queue = self.bot.controller.get_request_progress()
            labels = {
                "playing": "▶ 再生中",
                "ready": "✅ 作成完了",
                "generating": "⚙ 生成中",
                "queued": "⏳ 生成待ち",
            }
            waiting = sum(row.status != "playing" for row in queue)
            ready = sum(row.status == "ready" for row in queue)
            lines = [f"待ち曲：{waiting}件（うち作成完了 {ready}件）"]
            for index, row in enumerate(queue[:10], 1):
                eta = "現在" if row.status == "playing" else format_eta(row.estimated_wait_sec)
                lines.append(
                    f"{index}. {labels[row.status]} / {row.lyrics_mode.value}"
                    f" / {row.duration_sec}秒 / 再生目安：{eta}"
                )
            await reply(interaction, "\n".join(lines))

    @app_commands.command(description="これから生成する曲の曲調を変更")
    @app_commands.describe(
        prompt="新しい曲調（省略すると初期設定に戻す）",
        now="現在の音声もスキップ",
        reset="曲調を初期設定に戻す",
    )
    async def mood(
        self,
        interaction: discord.Interaction,
        prompt: Mood | None = None,
        now: bool = False,
        reset: bool = False,
    ) -> None:
        if not await self.bot.allowed(interaction):
            return
        if reset and prompt is not None:
            await reply(interaction, "reset と prompt はどちらか一方を指定してください。")
        elif prompt is None:
            self.bot.controller.reset_mood(now=now)
            await reply(interaction, "曲調を初期設定に戻しました。")
        else:
            self.bot.controller.set_mood(text(prompt, 400), now=now)
            await reply(interaction, "次の生成から曲調を変更します。")

    @app_commands.command(description="再生中の音声をスキップ")
    async def skip(self, interaction: discord.Interaction) -> None:
        if await self.bot.allowed(interaction):
            skipped = self.bot.controller.skip_track()
            await reply(
                interaction, "スキップしました。" if skipped else "再生中の音声はありません。"
            )

    @app_commands.command(description="まとめて生成する曲数とアナウンス数を調整")
    async def batch(
        self,
        interaction: discord.Interaction,
        preset: BatchProfile,
        tracks: app_commands.Range[int, 1, 10] | None = None,
        announcements: app_commands.Range[int, 0, 10] | None = None,
    ) -> None:
        if await self.bot.allowed(interaction):
            if preset != BatchProfile.CUSTOM and (tracks is not None or announcements is not None):
                await reply(interaction, "件数を指定する場合は custom を選んでください。")
                return
            settings = self.bot.controller.set_batch(preset, tracks, announcements)
            await reply(
                interaction,
                f"1回に{settings.tracks_per_batch}曲、"
                f"アナウンス{settings.announcements_per_batch}本にしました。",
            )

    @app_commands.command(description="番組を作り置き（完了は /radio status で確認）")
    async def prebake(
        self,
        interaction: discord.Interaction,
        minutes: app_commands.Range[int, 10, 720],
        mood: Mood | None = None,
        dj: Identifier | None = None,
    ) -> None:
        if not await self.bot.allowed(interaction):
            return
        if dj is not None and identifier(dj) not in self.bot.controller.djs:
            await reply(interaction, "指定したDJが見つかりません。")
            return
        if self.bot.start_bake(minutes, text(mood, 400) if mood is not None else None, dj):
            await reply(interaction, "作り置きを開始しました。/radio status で確認できます。")
        else:
            await reply(
                interaction, "現在は作り置きを開始できません。運転モードを確認してください。"
            )

    @app_commands.command(description="ゲームモードを切替（on は生成を停止し完成済み音声のみ再生）")
    async def gamemode(
        self,
        interaction: discord.Interaction,
        mode: Literal["on", "off"],
        show_id: Identifier | None = None,
    ) -> None:
        if not await self.bot.allowed(interaction):
            return
        if show_id is not None:
            identifier(show_id)
            if mode != "on":
                await reply(interaction, "番組IDは on のときだけ指定できます。")
                return
        await interaction.response.defer(ephemeral=True, thinking=True)
        if not await self.bot.allowed(interaction):
            return
        ctrl = self.bot.controller
        ctrl.set_gamemode(mode == "on", show_id)
        if mode == "on":
            await ctrl.gpu.wait_idle()
        await reply(interaction, f"現在のモード：{ctrl.get_status().mode.value}")

    @app_commands.command(description="番組へ匿名のお便りを送る（読み上げ対象）")
    @app_commands.checks.cooldown(2, 30)
    async def mail(
        self, interaction: discord.Interaction, message: app_commands.Range[str, 1, 600]
    ) -> None:
        if await self.bot.allowed(interaction, listener=True):
            self.bot.controller.send_mail(
                ListenerMail(sender="匿名リスナー", message=text(message, 600))
            )
            await reply(interaction, "お便りを受け付けました。")

    @app_commands.command(description="ニュース枠をリクエスト")
    @app_commands.describe(area="天気を聞きたい地名（例: 札幌、静岡、沖縄）")
    async def news(
        self,
        interaction: discord.Interaction,
        category: Category | None = None,
        area: app_commands.Range[str, 1, 32] | None = None,
    ) -> None:
        if await self.bot.allowed(interaction):
            try:
                accepted = self.bot.controller.trigger_news(category, area=area)
            except ValueError:
                await reply(
                    interaction, "対応していない地名です（例: 東京・大阪・札幌・静岡・那覇 など）。"
                )
                return
            topic = f"{area.strip()}の天気" if area else "ニュース"
            if area and category not in (None, "weather"):
                topic += "・ニュース"
            await reply(
                interaction,
                f"{topic}を予約しました。" if accepted else "ニュースは利用できません。",
            )

    @app_commands.command(description="再生中の音量を確認・変更")
    @app_commands.describe(level="音量（%）", delta="現在の音量からの増減（%）")
    async def volume(
        self,
        interaction: discord.Interaction,
        level: app_commands.Range[int, 10, 150] | None = None,
        delta: app_commands.Range[int, -50, 50] | None = None,
    ) -> None:
        if not await self.bot.allowed(interaction):
            return
        try:
            vol = self.bot.controller.set_volume(level, delta=delta)
        except ValueError as exc:
            await reply(interaction, str(exc))
            return
        if level is None and delta is None:
            await reply(interaction, f"現在の音量は {vol}% です。")
        else:
            await reply(interaction, f"音量を {vol}% にしました。")

    @app_commands.command(description="放送・GPU・キュー・作り置きの状態を確認")
    async def status(self, interaction: discord.Interaction) -> None:
        if await self.bot.allowed(interaction, listener=True):
            state = self.bot.controller.get_status()
            rows = self.bot.controller.get_request_progress()
            pending = [row for row in rows if row.status != "playing"]
            eta = format_eta(pending[0].estimated_wait_sec) if pending else "なし"
            statuses = [row.status for row in rows]
            await reply(
                interaction,
                f"放送：{state.mode.value} / GPU：{state.active_gpu_slot.value}\n"
                f"再生中 {statuses.count('playing')}件 / 作成完了 {statuses.count('ready')}件 / "
                f"生成中 {statuses.count('generating')}件 / 生成待ち {statuses.count('queued')}件\n"
                f"次のリクエスト再生目安：{eta}\n"
                f"待ち曲：{len(pending)}件 / お便り：{state.queued_mails}件\n"
                f"音量：{state.volume_percent}% / バッチ：{state.batch.profile.value}"
                f" / 作り置き：{self.bot.bake_status}",
            )
