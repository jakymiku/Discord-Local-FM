"""Short-lived, owner-bound, private Discord forms. Never accept filesystem paths."""

from __future__ import annotations

import discord
from discord import ui

from discord_local_fm.core.models import DJPersona, TrackRequest

from .discord_radio import RadioBot, command_error, reply, request_receipt


def text(value: str, limit: int, *, multiline: bool = False) -> str:
    value = value.strip().replace("\r\n", "\n")
    if not 1 <= len(value) <= limit or any(
        not c.isprintable() and c != "　" and not (multiline and c == "\n") for c in value
    ):
        raise ValueError("Invalid form value")
    return value


class RadioModal(ui.Modal):
    def __init__(self, bot: RadioBot, owner: discord.Interaction, title: str) -> None:
        super().__init__(title=title, timeout=300)
        self.bot = bot
        self.owner_id = owner.user.id
        self.channel_id = owner.user.voice.channel.id
        self.submitted = False

    def field(self, label: str, length: int, *, multiline: bool = False) -> ui.TextInput:
        entry = ui.TextInput(
            style=discord.TextStyle.paragraph if multiline else discord.TextStyle.short,
            min_length=1,
            max_length=length,
        )
        self.add_item(ui.Label(text=label, component=entry))
        return entry

    async def accept(self, interaction: discord.Interaction, *, listener: bool = False) -> bool:
        if self.submitted or interaction.user.id != self.owner_id:
            return False
        if not await self.bot.allowed(interaction, listener=listener):
            return False
        if interaction.user.voice.channel.id != self.channel_id:
            await reply(interaction, "放送チャンネルが変わりました。もう一度入力してください。")
            return False
        self.submitted = True
        return True

    async def on_error(self, interaction: discord.Interaction, error: Exception) -> None:
        await command_error(interaction, error)


class LyricsModal(RadioModal):
    def __init__(self, bot: RadioBot, owner: discord.Interaction, request: TrackRequest) -> None:
        super().__init__(bot, owner, "リクエスト曲の歌詞")
        self.request = request
        self.lyrics = self.field("放送用の歌詞（端末に保存されます）", 4000, multiline=True)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        if await self.accept(interaction, listener=True):
            self.request.lyrics_text = text(self.lyrics.value, 4000, multiline=True)
            self.bot.controller.queue_track(self.request)
            await reply(interaction, request_receipt(self.bot.controller, self.request.request_id))


class DJModal(RadioModal):
    def __init__(self, bot: RadioBot, owner: discord.Interaction, preset: str) -> None:
        super().__init__(bot, owner, "カスタムDJの追加")
        self.preset = preset
        self.name = self.field("DJ名", 60)
        self.voice = self.field("声の特徴", 300)
        self.style = self.field("通常の話し方", 300)
        self.news = self.field("ニュースの読み方", 300)
        self.persona = self.field("人物像・トーク方針", 1000, multiline=True)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        if await self.accept(interaction):
            self.bot.controller.add_dj(
                DJPersona(
                    dj_id=self.preset,
                    name=text(self.name.value, 60),
                    voice_caption=text(self.voice.value, 300),
                    default_style_caption=text(self.style.value, 300),
                    news_style_caption=text(self.news.value, 300),
                    persona_prompt=text(self.persona.value, 1000, multiline=True),
                )
            )
            await reply(
                interaction, f"DJを追加しました。/radio dj select で `{self.preset}` を選べます。"
            )
